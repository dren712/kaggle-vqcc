"""PyTorch optimizer for the compressed DF-THC Gram objective."""

import os

import numpy as np
import torch

from vqcc.dfthcsos_factorize import ABS_EPS, symmetric_pairs, vector_angles


def angle_paths(edges):
    paths = [[] for _ in range(len(edges) + 1)]
    for k, (parent, child) in enumerate(edges):
        paths[child] = [*paths[parent], 2 * k + 1]
        paths[parent].append(2 * k)
    width = max(1, max(map(len, paths)))
    return np.array([path + [2 * len(edges)] * (width - len(path)) for path in paths])


def decode_angles(angles, paths):
    terms = torch.stack((angles.cos(), angles.sin()), dim=-1).flatten(-2)
    terms = torch.cat((terms, angles.new_ones((*angles.shape[:-1], 1))), dim=-1)
    rows = torch.ones_like(terms[..., paths[:, 0]])
    for column in paths.T:
        rows = rows * terms[..., column]
    return rows


def _gram_objective(x, basis, diagonal, weights, sparsity, offsets=None):
    projected = x @ basis
    perp = x - projected @ basis.T
    gram_projected = projected @ projected.T
    gram_perp = perp @ perp.T
    residual = projected.T @ projected - diagonal
    loss = residual.square().sum() + 2 * (gram_projected * gram_perp).sum()
    loss = loss + gram_perp.square().sum()
    if sparsity:
        l1 = (weights.square() + ABS_EPS).sqrt().sum(dim=1)
        end = weights.sum(dim=1)
        if offsets is not None:
            end = end + offsets
        l1 = l1 + (end.square() + ABS_EPS).sqrt()
        loss = loss + (0.25 * sparsity) * l1.square().sum()
    return loss


def fit_angle_words(u, w, reference_factor, edges, brot, sparsity, steps, *, device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        return _fit_angle_words(u, w, reference_factor, edges, brot, sparsity, steps, device)
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def _fit_angle_words(u, w, reference_factor, edges, brot, sparsity, steps, device):
    dtype = torch.float64 if brot > 20 else torch.float32

    def tensor(a):
        return torch.as_tensor(a, dtype=dtype, device=device)

    r, b, n = u.shape
    step = np.pi / (1 << (brot - 1))
    p, q, scale = symmetric_pairs(n)
    p, q = (torch.as_tensor(i, device=device) for i in (p, q))
    scale = tensor(scale)
    values = np.sum(reference_factor**2, axis=0)
    basis = tensor(np.ascontiguousarray(reference_factor / np.sqrt(values)))
    diagonal = torch.diag(tensor(values))
    paths = torch.as_tensor(angle_paths(edges), device=device)
    angles = torch.nn.Parameter(tensor(vector_angles(u.reshape(-1, n), edges)))
    weights = torch.nn.Parameter(tensor(w).clone(memory_format=torch.contiguous_format))

    def objective(mix):
        snapped = (angles / step).round() * step
        forward = angles + mix * (snapped - angles).detach()
        rows = decode_angles(forward, paths).reshape(r, b, n)
        phi = rows[..., p] * rows[..., q] * scale
        x = (weights.transpose(-1, -2) @ phi).reshape(r * w.shape[-1], -1)
        return _gram_objective(x, basis, diagonal, weights, sparsity)

    optimizer = torch.optim.Adam([
        {"params": [angles], "lr": min(step / 8, 0.003)},
        {"params": [weights], "lr": 0.0005},
    ])
    anneal = max(1, steps // 3)
    with torch.no_grad():
        best = (angles.clone(), weights.clone())
        best_loss = objective(1).item()
    for i in range(steps):
        mix = min(1, (i + 1) / anneal)
        optimizer.zero_grad()
        loss = objective(mix)
        loss.backward()
        if mix == 1 and loss.item() < best_loss:
            best_loss = loss.item()
            with torch.no_grad():
                best = (angles.clone(), weights.clone())
        optimizer.step()
    with torch.no_grad():
        if objective(1).item() < best_loss:
            best = (angles, weights)
        words = (best[0] / step).round().to(torch.int64) % (1 << brot)
        return words.cpu().numpy(), best[1].double().cpu().numpy()


def fit_gram(u, w, reference_factor, sparsity, iterations, *, device, seed,
             adam_iterations=0, joint=None):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available to PyTorch")
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
            torch.random.default_generator.manual_seed(seed)
            if device == "cuda":
                torch.cuda.manual_seed(seed)
            return _fit_gram(u, w, reference_factor, sparsity, iterations, device, adam_iterations,
                             joint)
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def _fit_gram(u, w, reference_factor, sparsity, iterations, device, adam_iterations, joint):
    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    p, q, scale = symmetric_pairs(u.shape[-1])
    p = torch.as_tensor(p, device=device)
    q = torch.as_tensor(q, device=device)
    scale = tensor(scale)
    values = np.sum(reference_factor**2, axis=0)
    basis = tensor(np.ascontiguousarray(reference_factor / np.sqrt(values)))
    diagonal = torch.diag(tensor(values))
    v = torch.nn.Parameter(tensor(u).clone(memory_format=torch.contiguous_format))
    weight_params = torch.nn.Parameter(tensor(w).clone(memory_format=torch.contiguous_format))
    weight_scale = tensor(1.0)
    r, _, c = w.shape
    parameters = [v, weight_params]
    offsets = None
    if joint is not None:
        h_base, gap_base, gap_floor, initial_offsets = joint
        h_base = tensor(h_base)
        pair_index = np.empty((u.shape[-1], u.shape[-1]), dtype=np.int64)
        i, j = np.tril_indices(u.shape[-1])
        pair_index[i, j] = pair_index[j, i] = np.arange(len(i))
        pair_index = torch.as_tensor(pair_index, device=device)
        offsets = torch.nn.Parameter(tensor(initial_offsets).contiguous() * 10)
        parameters.append(offsets)

    def closure():
        for parameter in parameters:
            parameter.grad = None
        rows = v / torch.linalg.vector_norm(v, dim=-1, keepdim=True)
        weights = weight_params * weight_scale
        phi = rows[..., p] * rows[..., q] * scale
        x = (weights.transpose(-1, -2) @ phi).reshape(r * c, -1)
        identity = None if offsets is None else offsets / 10
        loss = _gram_objective(x, basis, diagonal, weights, sparsity, identity)
        if identity is not None:
            h = h_base - identity.flatten() @ x
            eigenvalues = torch.linalg.eigvalsh((h / scale)[pair_index])
            gap = gap_base + 2 * (-eigenvalues).relu().sum() + 0.5 * identity.square().sum()
            loss = loss + sparsity * eigenvalues.abs().sum()
            loss = loss + 1e-3 * (gap - gap_floor).square()
        loss.backward()
        return loss

    initial_loss = closure()
    gu, gw = torch.linalg.vector_norm(v.grad), torch.linalg.vector_norm(weight_params.grad)
    if not (torch.isfinite(initial_loss) & torch.isfinite(gu) & torch.isfinite(gw)):
        raise ValueError("non-finite initial Gram loss or gradient")
    if gu > 0 and gw > 0:
        with torch.no_grad():
            weight_scale = gu / gw
            weight_params.div_(weight_scale)

    if adam_iterations:
        adam = torch.optim.Adam(parameters, lr=1e-3)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(adam, adam_iterations, eta_min=1e-4)
        for _ in range(adam_iterations):
            adam.step(closure)
            schedule.step()

    lbfgs = torch.optim.LBFGS(
        parameters, max_iter=iterations, history_size=50, line_search_fn="strong_wolfe",
        tolerance_grad=0.0, tolerance_change=0.0,
    )
    lbfgs.step(closure)
    with torch.no_grad():
        rows = v.double()
        rows = rows / torch.linalg.vector_norm(rows, dim=-1, keepdim=True)
        result = (rows.cpu().numpy(), (weight_params.double() * weight_scale).cpu().numpy())
        if offsets is not None:
            return (*result, (offsets.double() / 10).cpu().numpy())
        return result
