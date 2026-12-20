"""Fit and encode a DF-THC factorization using the competition reference.

Run with `PYTHONPATH=data/verifiers python -m vqcc.dfthcsos_factorize OUT.npz`.
"""

import argparse
from collections import deque
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve
from scipy.optimize import linear_sum_assignment, minimize

STAGE1_ERROR_TARGET = 0.012
CONTINUOUS_ERROR_TARGET = 0.015
QUANTIZED_ERROR_TARGET = 0.0195
CONTINUOUS_GAP_MARGIN = 1e-4
QUANTIZED_GAP_MARGIN = 1e-5
ABS_EPS = 1e-12
REFERENCE_MODES = 550
REFERENCE_ERROR_CAP = 1e-3


def symmetric_pairs(n):
    p, q = np.tril_indices(n)
    return p, q, np.where(p == q, 1.0, np.sqrt(2.0))


def spectral_target(tei, shift, count):
    p, q, scale = symmetric_pairs(shift.shape[0])
    s = shift[p, q]
    identity = (p == q).astype(float)
    target = tei[p[:, None], q[:, None], p, q]
    target += (np.outer(s, identity) + np.outer(identity, s)) / 2
    target *= scale[:, None] * scale
    if not 1 <= count <= len(p):
        raise ValueError(f"mode count must be in [1, {len(p)}]")
    values, vectors = eigh(
        target, subset_by_index=(len(p) - count, len(p) - 1), check_finite=False
    )
    if values[0] <= 0:
        raise ValueError("not enough positive eigenmodes")
    modes = (vectors * np.sqrt(values)).T[::-1].copy()
    pivots = np.argmax(np.abs(modes), axis=1)
    modes *= np.sign(modes[np.arange(count), pivots])[:, None]
    return target, modes


def unpack_pairs(packed, n):
    p, q, scale = symmetric_pairs(n)
    out = np.empty((*packed.shape[:-1], n, n))
    out[..., p, q] = packed / scale
    out[..., q, p] = out[..., p, q]
    return out


def dictionary(u):
    p, q, scale = symmetric_pairs(u.shape[-1])
    return u[..., p] * u[..., q] * scale


def fit_weights(u, modes, ridge):
    d = dictionary(u)
    gram = d @ d.T
    gram.flat[:: len(u) + 1] += ridge
    return solve(gram, d @ modes.T, assume_a="pos", check_finite=False)


def cluster_modes(modes, n, groups, iterations=20):
    if not 1 <= groups <= len(modes) or len(modes) % groups or iterations < 1:
        raise ValueError("need a positive iteration count and equal nonempty mode groups")
    matrices = unpack_pairs(modes, n)
    squared = matrices @ matrices
    p, q, scale = symmetric_pairs(n)
    features = squared[:, p, q] * scale
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    centers = np.empty((groups, features.shape[1]))
    centers[0] = features[0]
    affinity = features @ centers[0]
    for j in range(1, groups):
        centers[j] = features[np.argmin(affinity)]
        affinity = np.maximum(affinity, features @ centers[j])

    capacity = len(modes) // groups
    slots = np.repeat(np.arange(groups), capacity)
    labels = np.full(len(modes), -1)
    for _ in range(iterations):
        rows, cols = linear_sum_assignment(-(features @ centers.T)[:, slots])
        new_labels = np.empty_like(labels)
        new_labels[rows] = slots[cols]
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        centers = np.stack([features[labels == j].mean(axis=0) for j in range(groups)])
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    return np.stack([modes[labels == j] for j in range(groups)])


def rank_one_pivots(vectors, amplitudes, count):
    """Pivoted QR on weighted projectors using their implicit Gram matrix."""
    residuals = amplitudes**2
    projections = np.empty((min(count, len(vectors)), len(vectors)))
    pivots = []
    tolerance = residuals.max(initial=0.0) * 1e-12
    for j in range(len(projections)):
        pivot = int(np.argmax(residuals))
        if residuals[pivot] <= tolerance:
            break
        col = amplitudes[pivot] * amplitudes * (vectors @ vectors[pivot])**2
        if j:
            col -= projections[:j, pivot] @ projections[:j]
        projections[j] = col / np.sqrt(residuals[pivot])
        residuals -= projections[j]**2
        residuals[pivot] = -np.inf
        pivots.append(pivot)
    return np.asarray(pivots, dtype=np.int64)


def initialize_block(modes, n, bases, ridge, rng):
    amplitudes, vectors = np.linalg.eigh(unpack_pairs(modes, n))
    candidates = np.swapaxes(vectors, -1, -2).reshape(-1, n)
    pivots = rank_one_pivots(candidates, np.abs(amplitudes).ravel(), bases)
    u = candidates[pivots]
    if len(u) < bases:
        u = np.vstack((u, rng.standard_normal((bases - len(u), n))))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    sign_pivots = np.argmax(np.abs(u), axis=1)
    u *= np.sign(u[np.arange(bases), sign_pivots])[:, None]
    return u, fit_weights(u, modes, ridge)


def initialize_factorization(tei, shift, r, b, c, ridge, seed):
    count = r * c
    target, modes = spectral_target(tei, shift, max(count, REFERENCE_MODES))
    factor = np.ascontiguousarray(modes[:REFERENCE_MODES].T)
    reference_error = float(np.linalg.norm(factor @ factor.T - target))
    if reference_error >= REFERENCE_ERROR_CAP:
        raise ValueError(f"rank-{REFERENCE_MODES} reference error is {reference_error:.6g} Ha")
    modes = modes[:count]
    rank_floor = np.sqrt(max(0.0, np.vdot(target, target) - np.sum(np.sum(modes**2, axis=1)**2)))
    n = shift.shape[0]
    groups = cluster_modes(modes, n, r)
    rng = np.random.default_rng(seed)
    u, w = (np.stack(parts) for parts in zip(
        *(initialize_block(m, n, b, ridge, rng) for m in groups)
    ))
    return target, factor, u, w, {
        "rank_error_2_floor": float(rank_floor), "reference_error_2": reference_error,
    }


def fit_block(modes, n, bases, iterations, ridge, sparsity, rng):
    amplitudes, vectors = np.linalg.eigh(unpack_pairs(modes, n))
    order = np.argsort(-np.abs(amplitudes).ravel(), kind="stable")[:bases]
    u = np.swapaxes(vectors, -1, -2).reshape(-1, n)[order]
    if len(u) < bases:
        u = np.vstack((u, rng.standard_normal((bases - len(u), n))))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    pivots = np.argmax(np.abs(u), axis=1)
    u *= np.sign(u[np.arange(bases), pivots])[:, None]
    w = fit_weights(u, modes, ridge)
    p, q, scale = symmetric_pairs(n)
    mode_weights = np.sum(modes**2, axis=1)
    mode_weights /= mode_weights.mean()

    def loss(params):
        v = params[: bases * n].reshape(bases, n)
        w = params[bases * n :].reshape(bases, -1)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        u = v / norms
        d = u[:, p] * u[:, q] * scale
        residual = w.T @ d - modes
        weighted = mode_weights[:, None] * residual
        smooth = np.sqrt(w**2 + 1e-12)
        l1 = np.sum(smooth, axis=0)
        value = (
            0.5 * np.sum(residual * weighted)
            + 0.5 * ridge * np.sum(w**2)
            + 0.5 * sparsity * np.sum(l1**2)
        )
        grad_w = d @ weighted.T + ridge * w + sparsity * l1 * w / smooth
        grad_u = 2 * np.einsum(
            "bij,bj->bi", unpack_pairs(w @ weighted, n), u, optimize=True
        )
        grad_v = (grad_u - np.sum(grad_u * u, axis=1, keepdims=True) * u) / norms
        return value, np.r_[grad_v.ravel(), grad_w.ravel()]

    result = minimize(
        loss,
        np.r_[u.ravel(), w.ravel()],
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": iterations, "ftol": 1e-12},
    )
    u = result.x[: bases * n].reshape(bases, n)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return u, result.x[bases * n :].reshape(w.shape)


def balanced_tree(n):
    return np.array([((i - 1) // 2, i) for i in range(1, n)], dtype=np.int64).reshape(-1, 2)


def orbital_tree(u, w):
    n = u.shape[-1]
    magnitudes = u.reshape(-1, n)**2
    weight = np.sum(w**2, axis=-1).ravel()
    affinity = magnitudes.T @ (magnitudes * weight[:, None])
    order = [0]
    remaining = list(range(1, n))
    for parent, _ in balanced_tree(n):
        child = int(np.argmax(affinity[order[parent], remaining]))
        order.append(remaining.pop(child))
    return np.asarray(order)[balanced_tree(n)]


def vector_angles(vectors, edges):
    v = np.array(vectors, dtype=float, copy=True)
    angles = np.empty((len(v), len(edges)))
    for k in reversed(range(len(edges))):
        p, q = edges[k]
        a, b = v[:, p], v[:, q]
        angles[:, k] = np.arctan2(b, a)
        v[:, p] = np.hypot(a, b)
    return angles


def encode_vectors(vectors, edges, brot):
    angles = vector_angles(vectors, edges)
    return np.rint(angles * (1 << (brot - 1)) / np.pi).astype(np.int64) % (1 << brot)


def angle_archive(words, edges, brot):
    zero_vectors = np.ones((len(words), len(edges) + 1), dtype=bool)
    zero_vectors[:, 0] = False
    for k, (parent, child) in enumerate(edges):
        word = words[:, k]
        parent_zero = zero_vectors[:, parent].copy()
        zero_vectors[:, child] = parent_zero | (word % (1 << (brot - 1)) == 0)
        if brot > 1:
            zero_vectors[:, parent] = parent_zero | (word % (1 << (brot - 1)) == 1 << (brot - 2))
    return {
        "tree_edges": edges, "angle_words": words,
        "zero_angle_mask": words == 0, "zero_vector_mask": zero_vectors,
    }


def optimize_offsets(h_base, x, w, gap_base, gap_minimum, initial=None):
    r, _, c = w.shape
    mats = x.reshape(-1, *h_base.shape)
    flat_mats = mats.reshape(len(mats), -1)
    w_sum = w.sum(axis=1).ravel()
    w_abs = np.abs(w).sum(axis=1).ravel()

    def spectral(offsets):
        h = h_base - (offsets @ flat_mats).reshape(h_base.shape)
        values, vectors = np.linalg.eigh(h)
        return h, values, vectors

    def objective(offsets):
        _, values, vectors = spectral(offsets)
        signed = (vectors * np.sign(values)) @ vectors.T
        end = offsets + w_sum
        magnitudes = np.abs(end) + w_abs
        return (
            np.abs(values).sum() + 0.25 * (magnitudes @ magnitudes),
            -flat_mats @ signed.ravel() + 0.5 * magnitudes * np.sign(end),
        )

    def gap(offsets):
        _, values, vectors = spectral(offsets)
        negative = vectors[:, values < 0]
        return (
            gap_base - 2 * values[values < 0].sum() + 0.5 * (offsets @ offsets),
            2 * (flat_mats @ (negative @ negative.T).ravel()) + offsets,
        )

    zero = np.zeros(len(mats))
    result = minimize(
        objective, zero if initial is None else initial.ravel(), jac=True, method="L-BFGS-B"
    )
    offsets = result.x
    if gap(offsets)[0] <= gap_minimum:
        constraint = {
            "type": "ineq",
            "fun": lambda a: gap(a)[0] - gap_minimum,
            "jac": lambda a: gap(a)[1],
        }
        feasible = zero if gap(zero)[0] > gap_minimum else None
        if feasible is None:
            feasible = zero.copy()
            feasible[0] = np.sqrt(2 * max(0.0, gap_minimum - gap_base) + 2.0)
        constrained = minimize(
            objective, feasible, jac=True, method="SLSQP", constraints=[constraint],
            options={"maxiter": 100, "ftol": 1e-9},
        )
        offsets = min(
            (a for a in (feasible, constrained.x) if gap(a)[0] >= gap_minimum),
            key=lambda a: objective(a)[0],
        )
    return offsets.reshape(r, c), spectral(offsets)[2].T


def gram_loss(target, target_norm_sq, x, *, reference_factor=None):
    gram = x @ x.T
    if reference_factor is None:
        xt = x @ target
        cross = np.vdot(xt, x)
    else:
        projected = x @ reference_factor
        xt = projected @ reference_factor.T
        cross = np.vdot(projected, projected)
    error_sq = np.vdot(gram, gram) - 2 * cross + target_norm_sq
    return error_sq, 4 * (gram @ x - xt)


def smooth_lambda2(w, offsets):
    w_abs = np.sqrt(w**2 + ABS_EPS)
    end = offsets + w.sum(axis=1)
    end_abs = np.sqrt(end**2 + ABS_EPS)
    l1 = end_abs + w_abs.sum(axis=1)
    scale = 0.5 * l1
    grad_offsets = scale * end / end_abs
    grad_w = scale[:, None, :] * w / w_abs + grad_offsets[:, None, :]
    return 0.25 * np.vdot(l1, l1), grad_w, grad_offsets


def _lbfgs_float32(fun, x, iterations, *, maxcor=50):
    history = deque(maxlen=maxcor)
    loss, grad = fun(x)
    if not np.isfinite(loss) or not np.all(np.isfinite(grad)):
        raise ValueError("non-finite initial Gram loss or gradient")
    for _ in range(iterations):
        direction = grad.copy()
        alpha = []
        for s, y, rho in reversed(history):
            a = rho * np.dot(s, direction)
            direction -= a * y
            alpha.append(a)
        if history:
            s, y, _ = history[-1]
            direction *= np.dot(s, y) / np.dot(y, y)
        for (s, y, rho), a in zip(history, reversed(alpha)):
            direction += (a - rho * np.dot(y, direction)) * s
        direction *= -1
        slope = np.dot(grad, direction)
        if slope >= 0 or not np.isfinite(slope):
            history.clear()
            direction = -grad
            slope = -np.dot(grad, grad)
        if slope == 0:
            break
        step = np.float32(1)
        for _ in range(32):
            trial = x + step * direction
            if np.array_equal(trial, x):
                return x
            next_loss, next_grad = fun(trial)
            if (next_loss < loss and next_loss <= loss + np.float32(1e-4) * step * slope
                    and np.all(np.isfinite(next_grad))):
                s, y = trial - x, next_grad - grad
                sy = np.dot(s, y)
                if sy > 0:
                    history.append((s, y, np.float32(1) / sy))
                x, loss, grad = trial, next_loss, next_grad
                break
            step *= np.float32(0.5)
        else:
            return x
    return x


class _StageOneFit:
    def __init__(self, u, w, reference_factor, sparsity):
        self.u = u
        self.w = w
        self.sparsity = np.float32(sparsity)
        self.p, self.q, scale = symmetric_pairs(u.shape[-1])
        self.scale = scale.astype(np.float32)
        self.square = np.empty((*u.shape, u.shape[-1]), dtype=np.float32)
        values = np.sum(reference_factor**2, axis=0)
        self.basis = np.ascontiguousarray(reference_factor / np.sqrt(values), dtype=np.float32)
        self.values = values.astype(np.float32)
        self.diagonal = np.diag_indices(len(values))
        self.offsets = np.zeros((w.shape[0], w.shape[2]), dtype=np.float32)
        self.weight_scale = np.float32(1)

    def unpack(self, params):
        v = params[:self.u.size].reshape(self.u.shape)
        w = params[self.u.size:].reshape(self.w.shape) * self.weight_scale
        return v, w

    def __call__(self, params):
        v, w = self.unpack(params)
        norms = np.linalg.norm(v, axis=-1, keepdims=True)
        u = v / norms
        p, q, scale = self.p, self.q, self.scale
        phi = u[..., p] * u[..., q] * scale
        r, _, c = w.shape
        x = (w.swapaxes(-1, -2) @ phi).reshape(r * c, -1)
        projected = x @ self.basis
        perp = x - projected @ self.basis.T
        gram_projected = projected @ projected.T
        gram_perp = perp @ perp.T
        # Sum residuals in the reference subspace and its orthogonal complement
        # instead of subtracting nearly equal squared norms in float32.
        residual = projected.T @ projected
        residual[self.diagonal] -= self.values
        loss = (np.vdot(residual, residual) + np.float32(2) * np.vdot(gram_projected, gram_perp)
                + np.vdot(gram_perp, gram_perp))
        xt = (projected * self.values) @ self.basis.T
        gx = (np.float32(4) * ((gram_projected + gram_perp) @ x - xt)).reshape(r, c, -1)
        gw = phi @ gx.swapaxes(-1, -2)
        if self.sparsity:
            penalty, penalty_grad, _ = smooth_lambda2(w, self.offsets)
            loss += self.sparsity * np.float32(penalty)
            gw += self.sparsity * penalty_grad
        gp = (w @ gx) / scale
        self.square[..., p, q] = gp
        self.square[..., q, p] = gp
        gu = np.float32(2) * (self.square @ u[..., None])[..., 0]
        gu = (gu - np.sum(gu * u, axis=-1, keepdims=True) * u) / norms
        return loss, np.concatenate((gu.ravel(), (gw * self.weight_scale).ravel()))

    def optimize(self, iterations):
        self.weight_scale = np.float32(1)
        initial = np.concatenate((self.u.ravel(), self.w.ravel())).astype(np.float32)
        _, grad = self(initial)
        gu = np.linalg.norm(grad[:self.u.size])
        gw = np.linalg.norm(grad[self.u.size:])
        if gu > 0 and gw > 0 and np.isfinite(gu) and np.isfinite(gw):
            self.weight_scale = gu / gw
        initial[self.u.size:] /= self.weight_scale
        v, w = self.unpack(_lbfgs_float32(self, initial, iterations).astype(np.float64))
        return v / np.linalg.norm(v, axis=-1, keepdims=True), w


def smooth_hinge(x):
    if x <= 0:
        return 0.0, 0.0
    return x * (x / (1 + x)), 1 - (1 + x) ** -2


def energy_loss(x, w, offsets, h_packed, n, gap_base, gap_minimum):
    p, q, scale = symmetric_pairs(n)
    flat_offsets = offsets.ravel()
    h = h_packed - flat_offsets @ x
    values, vectors = np.linalg.eigh(unpack_pairs(h, n))
    magnitudes = np.sqrt(values**2 + ABS_EPS)
    negative = values < 0
    lam2, dlam_w, dlam_offsets = smooth_lambda2(w, offsets)
    norm = magnitudes.sum() + lam2
    gap = gap_base - 2 * values[negative].sum() + 0.5 * np.vdot(offsets, offsets)
    gap_loss, gap_grad = smooth_hinge(gap_minimum - gap)
    domain_loss, domain_grad = smooth_hinge(gap - 2 * norm + 1.0)
    rad = gap * (2 * norm - gap)
    effective = np.sqrt(max(rad, 1.0))
    effective_scale = 0.02
    # Penalize both sides of the allowed gap domain, even when sqrt is clipped.
    dnorm = -20 * domain_grad
    dgap = 10 * (domain_grad - gap_grad)
    if rad > 1:
        dnorm += effective_scale * gap / effective
        dgap += effective_scale * (norm - gap) / effective
    h_eigen_grad = dnorm * values / magnitudes - 2 * dgap * negative
    h_grad = ((vectors * h_eigen_grad) @ vectors.T)[p, q] * scale + 0.02 * h
    score = effective_scale * effective + 10 * (gap_loss + domain_loss) + 0.01 * np.vdot(h, h)
    return (
        score,
        -np.outer(flat_offsets, h_grad),
        dnorm * dlam_w,
        dnorm * dlam_offsets + dgap * offsets - (x @ h_grad).reshape(offsets.shape),
    )


class GramFit:
    def __init__(self, target, u, w, sparsity, *, fixed_u=False, energy=None,
                 reference_factor=None):
        self.target = target
        self.reference_factor = reference_factor
        if reference_factor is None:
            self.target_norm_sq = np.vdot(target, target)
        else:
            small_gram = reference_factor.T @ reference_factor
            self.target_norm_sq = np.vdot(small_gram, small_gram)
        self.u = u
        self.w_shape = w.shape
        self.sparsity = sparsity
        self.energy = energy
        self.fixed_u = fixed_u
        if fixed_u:
            self.phi = dictionary(u)
            if reference_factor is None:
                self.projected = (self.phi @ target) @ self.phi.swapaxes(-1, -2)
            else:
                projected_phi = self.phi @ reference_factor
                self.projected = projected_phi @ projected_phi.swapaxes(-1, -2)

    def pack(self, u, w, offsets):
        parts = [w.ravel()] if self.fixed_u else [u.ravel(), w.ravel()]
        if offsets is not None:
            parts.append(offsets.ravel())
        return np.concatenate(parts)

    def unpack(self, params):
        u_size = 0 if self.fixed_u else self.u.size
        v = self.u if self.fixed_u else params[:u_size].reshape(self.u.shape)
        w_size = np.prod(self.w_shape)
        w = params[u_size : u_size + w_size].reshape(self.w_shape)
        r, _, c = self.w_shape
        offsets = None if self.energy is None else params[u_size + w_size :].reshape(r, c)
        return v, w, offsets

    def __call__(self, params):
        v, w, offsets = self.unpack(params)
        r, _, c = w.shape
        n = v.shape[-1]
        norms = np.linalg.norm(v, axis=-1, keepdims=True)
        u = v if self.fixed_u else v / norms
        phi = self.phi if self.fixed_u else dictionary(u)
        x = (w.swapaxes(-1, -2) @ phi).reshape(r * c, -1)
        projected_grad = None
        if self.fixed_u:
            # Project only the target term into the fixed basis once, not each iteration.
            gram = x @ x.T
            tx_w = self.projected @ w
            error_sq = np.vdot(gram, gram) - 2 * np.vdot(w, tx_w) + self.target_norm_sq
            grad_x = 4 * (gram @ x)
            projected_grad = -4 * tx_w
        else:
            error_sq, grad_x = gram_loss(
                self.target, self.target_norm_sq, x, reference_factor=self.reference_factor
            )

        if self.energy is None:
            value = error_sq
            grad_w = np.zeros_like(w)
            if self.sparsity:
                lam2, grad_w, _ = smooth_lambda2(w, np.zeros((r, c)))
                value += self.sparsity * lam2
                grad_w *= self.sparsity
            grad_offsets = None
            scale = 1.0
        else:
            h_packed, gap_base, gap_minimum, error_cap = self.energy
            penalty, slope = smooth_hinge(error_sq / error_cap**2 - 1)
            scale = slope / error_cap**2
            value, energy_x, grad_w, grad_offsets = energy_loss(
                x, w, offsets, h_packed, n, gap_base, gap_minimum
            )
            value += penalty
            grad_x = scale * grad_x + energy_x
        grad_x = grad_x.reshape(r, c, -1)
        grad_w += phi @ grad_x.swapaxes(-1, -2)
        if self.fixed_u:
            grad_w += scale * projected_grad
            grad_v = None
        else:
            grad_u = 2 * (unpack_pairs(w @ grad_x, n) @ u[..., None])[..., 0]
            grad_v = (grad_u - np.sum(grad_u * u, axis=-1, keepdims=True) * u) / norms
        return value, self.pack(grad_v, grad_w, grad_offsets)

    def optimize(self, w, iterations, offsets=None, *, maxcor=10):
        result = minimize(
            self, self.pack(self.u, w, offsets), jac=True, method="L-BFGS-B",
            options={"maxiter": iterations, "maxcor": maxcor, "ftol": 1e-12},
        )
        v, w, offsets = self.unpack(result.x)
        return v / np.linalg.norm(v, axis=-1, keepdims=True), w, offsets


def packed_factors(u, w):
    return (w.swapaxes(-1, -2) @ dictionary(u)).reshape(w.shape[0] * w.shape[2], -1)


def ridge_offsets(x, h, ridge):
    # Use the residual explicitly to avoid squaring the condition number in X.T.
    reg = np.sqrt(ridge) * np.eye(len(x))
    return np.linalg.lstsq(np.vstack((x.T, reg)), np.r_[h, np.zeros(len(x))], rcond=None)[0]


def polish_offsets(x, w, offsets, h_base, h_packed, gap_base, gap_minimum, ridge, iterations):
    r, _, c = w.shape
    n = h_base.shape[0]
    ridge_seed = ridge_offsets(x, h_packed, ridge).reshape(r, c)
    lcu_seed, _ = optimize_offsets(
        h_base, unpack_pairs(x, n), w, gap_base, gap_minimum, initial=ridge_seed
    )

    def loss(params):
        value, _, _, gradient = energy_loss(
            x, w, params.reshape(r, c), h_packed, n, gap_base, gap_minimum
        )
        return value, gradient.ravel()

    result = minimize(
        loss, lcu_seed.ravel(), jac=True, method="L-BFGS-B",
        options={"maxiter": 4 * iterations, "ftol": 1e-12},
    )
    candidates = (offsets, ridge_seed, lcu_seed, result.x.reshape(r, c))
    feasible = []
    w_abs = np.abs(w).sum(axis=1)
    w_sum = w.sum(axis=1)
    for candidate in candidates:
        h = unpack_pairs(h_packed - candidate.ravel() @ x, n)
        values = np.linalg.eigvalsh(h)
        gap = gap_base - 2 * values[values < 0].sum() + 0.5 * np.vdot(candidate, candidate)
        norm = np.abs(values).sum() + 0.25 * np.sum((w_abs + np.abs(candidate + w_sum))**2)
        if gap > gap_minimum and gap < 2 * norm:
            feasible.append((gap * (2 * norm - gap), candidate))
    return min(feasible, key=lambda pair: pair[0])[1] if feasible else offsets


def error_and_h(target, u, w, h_packed, offsets, n):
    x = packed_factors(u, w)
    h = unpack_pairs(h_packed - offsets.ravel() @ x, n)
    return float(np.linalg.norm(x.T @ x - target)), h


def factorize(r, b, c, brot, iterations, ridge, sparsity, seed, *, backend=None,
              adam_iterations=0, continuous_only=False, initial_factors=None,
              quantization_steps=0, tree="balanced", joint_offsets=False):
    from dfthcsos.scoreinfra import dfthc_math as math
    from dfthcsos.scoreinfra import reference
    from dfthcsos.verify import E_GAP_FLOOR, SubmissionInputs, evaluate_words

    ref = reference.load_reference(reference.check_fcidump())
    n = ref["orbitals"]
    shifts = reference.load_fixed_shifts()
    s = math.symmetric_from_lower(shifts["Hsym_lower"], n).astype(float)
    beta_1 = float(shifts["H1_I"]) - 0.5 * np.trace(s)
    target, reference_factor, u, w, tracker = initialize_factorization(
        ref["tei"], s, r, b, c, ridge, seed
    )
    initial_offsets = None
    if initial_factors is not None:
        with np.load(initial_factors) as factors:
            u = np.asarray(factors["U"], dtype=np.float64)
            w = np.asarray(factors["W"], dtype=np.float64)
            if joint_offsets and "H2_I" in factors:
                initial_offsets = np.asarray(factors["H2_I"], dtype=np.float64)
        if u.shape != (r, b, n) or w.shape != (r, b, c):
            raise ValueError("initial factors must match the requested R, B, C and reference N")
        norms = np.linalg.norm(u, axis=-1, keepdims=True)
        if not (np.isfinite(norms).all() and np.all(norms > 0) and np.isfinite(w).all()):
            raise ValueError("initial factors must have finite weights and finite nonzero row norms")
        u = u / norms
        if initial_offsets is not None:
            if initial_offsets.shape != (r, c) or not np.isfinite(initial_offsets).all():
                raise ValueError("initial H2_I must have shape (R, C) and finite values")
            initial_offsets = initial_offsets - w.sum(axis=1)
    gap_base = reference.UPPER_ENERGY - ref["ecore"] + ref["electrons"] * beta_1
    h_base = ref["h1_thc"] - 0.5 * ref["electrons"] * s + beta_1 * np.eye(n)
    p, q, scale = symmetric_pairs(n)
    h_packed = h_base[p, q] * scale
    zero = np.zeros((r, c))
    joint = None
    if joint_offsets:
        if backend is None:
            raise ValueError("joint offsets require a PyTorch backend")
        if initial_offsets is None:
            initial_offsets = ridge_offsets(packed_factors(u, w), h_packed, ridge).reshape(r, c)
        joint = (h_packed, gap_base, E_GAP_FLOOR + CONTINUOUS_GAP_MARGIN, initial_offsets)
    tracker["seed_error_2"], _ = error_and_h(target, u, w, h_packed, zero, n)

    offsets = None
    if backend is None:
        u, w = _StageOneFit(u, w, reference_factor, sparsity).optimize(iterations)
    else:
        from vqcc.dfthcsos_torch import fit_gram

        fit = fit_gram(
            u, w, reference_factor, sparsity, iterations, device=backend, seed=seed,
            adam_iterations=adam_iterations, joint=joint,
        )
        u, w = fit[:2]
        if joint is not None:
            offsets = fit[2]
    x = packed_factors(u, w)
    tracker["stage1_error_2"], _ = error_and_h(target, u, w, h_packed, zero, n)
    ridge_seed = ridge_offsets(x, h_packed, ridge).reshape(r, c)
    if offsets is None:
        offsets = ridge_seed
    tracker["zero_offset_h_fro"] = float(np.linalg.norm(h_packed))
    tracker["ridge_offset_h_fro"] = float(np.linalg.norm(h_packed - ridge_seed.ravel() @ x))

    continuous_gap_floor = E_GAP_FLOOR + CONTINUOUS_GAP_MARGIN
    if continuous_only:
        offsets = polish_offsets(
            x, w, offsets, h_base, h_packed, gap_base, continuous_gap_floor, ridge, iterations
        )
        error, h = error_and_h(target, u, w, h_packed, offsets, n)
        one_body = np.linalg.eigh(h)[1].T
        vectors = np.vstack((one_body, u.reshape(-1, n)))
        metrics = math.evaluate_dfthc_vectors(
            vectors, w, offsets, s, beta_1, ref, energy_upper=reference.UPPER_ENERGY
        )
        tracker["continuous_error_2"] = error
        tracker["continuous_E_gap"] = metrics["E_gap"]
        arrays = {
            "U": u, "W": w, "H2_I": offsets + w.sum(axis=1), **shifts,
            "one_body_vectors": one_body,
        }
        return arrays, tracker, metrics

    offsets, _ = optimize_offsets(
        h_base, unpack_pairs(x, n), w, gap_base, continuous_gap_floor, initial=offsets
    )
    energy = (h_packed, gap_base, continuous_gap_floor, CONTINUOUS_ERROR_TARGET)
    u, w, offsets = GramFit(target, u, w, sparsity, energy=energy).optimize(w, iterations, offsets)
    tracker["continuous_error_2"], h = error_and_h(target, u, w, h_packed, offsets, n)
    values = np.linalg.eigvalsh(h)
    tracker["continuous_E_gap"] = float(
        gap_base - 2 * values[values < 0].sum() + 0.5 * np.vdot(offsets, offsets)
    )

    edges = orbital_tree(u, w) if tree == "affinity" else balanced_tree(n)
    if quantization_steps:
        from vqcc.dfthcsos_torch import fit_angle_words

        two_body_words, w = fit_angle_words(
            u, w, reference_factor, edges, brot, sparsity, quantization_steps, device=backend,
        )
    else:
        two_body_words = encode_vectors(u.reshape(-1, n), edges, brot)
    decoded = math.reconstruct_u_vectors(two_body_words / (1 << (brot - 1)), edges)
    decoded = decoded.reshape(r, b, n)
    decoded /= np.linalg.norm(decoded, axis=-1, keepdims=True)
    tracker["rounded_before_refit_error_2"], _ = error_and_h(
        target, decoded, w, h_packed, offsets, n
    )
    energy = (h_packed, gap_base, E_GAP_FLOOR + QUANTIZED_GAP_MARGIN, QUANTIZED_ERROR_TARGET)
    _, w, offsets = GramFit(target, decoded, w, sparsity, fixed_u=True, energy=energy).optimize(
        w, iterations, offsets
    )
    offsets = polish_offsets(
        packed_factors(decoded, w), w, offsets, h_base, h_packed, gap_base,
        E_GAP_FLOOR + QUANTIZED_GAP_MARGIN, ridge, iterations,
    )
    _, h = error_and_h(target, decoded, w, h_packed, offsets, n)
    tracker["quantized_h_fro"] = float(np.linalg.norm(h))
    one_body = np.linalg.eigh(h)[1].T
    words = np.vstack((encode_vectors(one_body, edges, brot), two_body_words))
    params = {"U": decoded, "W": w, "H2_I": offsets + w.sum(axis=1), **shifts}
    inputs = SubmissionInputs(
        factorization_file=None,
        params=params,
        ref=ref,
        w=w,
        W=params["H2_I"] - w.sum(axis=1),
        S=s,
        beta_1=beta_1,
        energy_upper=reference.UPPER_ENERGY,
    )
    metrics = evaluate_words(inputs, words, edges, brot)
    return {**params, **angle_archive(words, edges, brot)}, tracker, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="output NPZ, or directory with --emit-circuits")
    parser.add_argument("--r", type=int, default=9)
    parser.add_argument("--b", type=int, default=127)
    parser.add_argument("--c", type=int, default=35)
    parser.add_argument("--brot", type=int, default=7)
    parser.add_argument("--iterations", "--iters", type=int, default=120)
    parser.add_argument("--ridge", type=float, default=1e-7)
    parser.add_argument("--sparsity", type=float, default=1e-8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", choices=("numpy", "auto", "cuda", "cpu"), default="numpy",
                        help="PyTorch auto-selects CUDA or CPU; default: existing NumPy fit")
    parser.add_argument("--adam-iterations", type=int, default=0,
                        help="optional PyTorch Adam steps before L-BFGS")
    parser.add_argument("--initial-factors", type=Path, help="warm-start NPZ with matching U and W")
    parser.add_argument("--tree", choices=("balanced", "affinity"), default="balanced")
    parser.add_argument("--joint-offsets", action="store_true",
                        help="fit the one-body offsets together with the Gram factors on PyTorch")
    parser.add_argument("--quantization-steps", type=int, default=0,
                        help="Adam steps with straight-through angles before the fixed-word refit")
    parser.add_argument("--continuous-only", action="store_true",
                        help="write continuous factors and skip angle quantization")
    parser.add_argument("--emit-circuits", action="store_true", help="write a submission directory")
    parser.add_argument("--batch-size", type=int, help="ANGLE words per batch (default: 5)")
    parser.add_argument("--block-size", type=int, help="override automatic QROAM block selection")
    args = parser.parse_args()
    if min(args.r, args.b, args.c, args.iterations) < 1 or not 1 <= args.brot <= 53:
        parser.error("r, b, c and iterations must be positive; brot must be in [1, 53]")
    if not np.isfinite(args.ridge) or args.ridge <= 0:
        parser.error("ridge must be finite and positive")
    if not np.isfinite(args.sparsity) or args.sparsity < 0 or args.seed < 0:
        parser.error("sparsity must be finite and non-negative; seed must be non-negative")
    if args.adam_iterations < 0 or (args.adam_iterations and args.backend == "numpy"):
        parser.error("adam-iterations must be non-negative and requires a PyTorch backend")
    if args.quantization_steps < 0 or (args.quantization_steps and
                                       (args.backend == "numpy" or args.continuous_only)):
        parser.error("quantization-steps must be non-negative and requires a quantized PyTorch fit")
    if args.joint_offsets and args.backend == "numpy":
        parser.error("--joint-offsets requires a PyTorch backend")
    if args.continuous_only and args.emit_circuits:
        parser.error("--continuous-only cannot emit circuits")
    if not args.emit_circuits and (args.batch_size is not None or args.block_size is not None):
        parser.error("--batch-size and --block-size require --emit-circuits")
    out = args.out
    if args.emit_circuits:
        from vqcc.dfthcsos_circuits import write_angle_k_family

        batch_size = 5 if args.batch_size is None else args.batch_size
        if batch_size < 1:
            parser.error("--batch-size must be positive")
        out = args.out / "submission.npz"
        if out.exists():
            parser.error(f"submission file already exists: {out}")
    from dfthcsos.verify import ERROR_2_THRESHOLD, E_GAP_FLOOR, passes_accuracy

    start = time.perf_counter()
    arrays, tracker, metrics = factorize(
        args.r, args.b, args.c, args.brot, args.iterations, args.ridge, args.sparsity, args.seed,
        backend=None if args.backend == "numpy" else args.backend,
        adam_iterations=args.adam_iterations, continuous_only=args.continuous_only,
        initial_factors=args.initial_factors,
        quantization_steps=args.quantization_steps, tree=args.tree, joint_offsets=args.joint_offsets,
    )
    if args.emit_circuits:
        write_angle_k_family(
            arrays["angle_words"], args.brot, batch_size, args.out, block_size=args.block_size
        )
    np.savez(out, **arrays)
    if args.continuous_only:
        passed = tracker["continuous_error_2"] < ERROR_2_THRESHOLD and passes_accuracy(metrics)
    else:
        passed = (
            tracker["continuous_error_2"] < CONTINUOUS_ERROR_TARGET
            and tracker["continuous_E_gap"] > E_GAP_FLOOR + CONTINUOUS_GAP_MARGIN
            and passes_accuracy(metrics)
            and metrics["error_2"] <= QUANTIZED_ERROR_TARGET
            and metrics["E_gap"] > E_GAP_FLOOR + QUANTIZED_GAP_MARGIN
        )
    print(json.dumps({
        "R": args.r,
        "B": args.b,
        "C": args.c,
        **tracker,
        "continuous_error_2_mHa": 1e3 * tracker["continuous_error_2"],
        "stage1_target_met": tracker["stage1_error_2"] < STAGE1_ERROR_TARGET,
        **metrics,
        "runtime_seconds": time.perf_counter() - start,
        "status": "PASS" if passed else "FAIL",
    }, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
