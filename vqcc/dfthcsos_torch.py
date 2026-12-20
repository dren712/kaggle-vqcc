"""PyTorch optimizer for the compressed DF-THC Gram objective."""

import os

import numpy as np
import torch

from vqcc.dfthcsos_factorize import ABS_EPS, symmetric_pairs


def fit_gram(u, w, reference_factor, sparsity, iterations, *, device, seed,
             adam_iterations=0):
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
            return _fit_gram(u, w, reference_factor, sparsity, iterations, device, adam_iterations)
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def _fit_gram(u, w, reference_factor, sparsity, iterations, device, adam_iterations):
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

    def closure():
        v.grad = weight_params.grad = None
        rows = v / torch.linalg.vector_norm(v, dim=-1, keepdim=True)
        weights = weight_params * weight_scale
        phi = rows[..., p] * rows[..., q] * scale
        x = (weights.transpose(-1, -2) @ phi).reshape(r * c, -1)
        projected = x @ basis
        perp = x - projected @ basis.T
        gram_projected = projected @ projected.T
        gram_perp = perp @ perp.T
        residual = projected.T @ projected - diagonal
        loss = residual.square().sum() + 2 * (gram_projected * gram_perp).sum()
        loss = loss + gram_perp.square().sum()
        if sparsity:
            l1 = (weights.square() + ABS_EPS).sqrt().sum(dim=1)
            l1 = l1 + (weights.sum(dim=1).square() + ABS_EPS).sqrt()
            loss = loss + (0.25 * sparsity) * l1.square().sum()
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
        adam = torch.optim.Adam([v, weight_params], lr=1e-3)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(adam, adam_iterations, eta_min=1e-4)
        for _ in range(adam_iterations):
            adam.step(closure)
            schedule.step()

    lbfgs = torch.optim.LBFGS(
        [v, weight_params], max_iter=iterations, history_size=50, line_search_fn="strong_wolfe",
        tolerance_grad=0.0, tolerance_change=0.0,
    )
    lbfgs.step(closure)
    with torch.no_grad():
        rows = v.double()
        rows = rows / torch.linalg.vector_norm(rows, dim=-1, keepdim=True)
        return rows.cpu().numpy(), (weight_params.double() * weight_scale).cpu().numpy()
