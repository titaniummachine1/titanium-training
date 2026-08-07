"""Muon optimizer — orthogonalized momentum for 2D weight matrices.

Muon applies Newton-Schulz orthogonalization to the momentum buffer before
the update step. This produces better-conditioned gradients and faster
convergence than AdamW. Only 2D parameters (weight matrices) use Muon;
1D parameters (biases) fall back to AdamW-style updates.

All operations are standard matmuls and elementwise ops — fully GPU-friendly,
no CPU fallback like AdamW's aten::lerp.

Reference: Keller Jordan, "Muon: An optimizer for neural network training"
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def zeropower_via_svd(g: torch.Tensor) -> torch.Tensor:
    """Compute the matrix sign function via SVD: U @ V^T where g = U @ S @ V^T.

    Expects a 2D tensor on CPU. Returns result on CPU.
    Caller handles GPU↔CPU transfer.
    """
    assert g.ndim == 2
    assert not g.is_cuda, "zeropower_via_svd expects CPU tensor"
    U, _, Vh = torch.linalg.svd(g.float(), full_matrices=False)
    return U @ Vh


class Muon:
    """Muon optimizer with AdamW fallback for 1D parameters.

    Args:
        params: model parameters (will be split into 2D/1D groups)
        lr: learning rate for Muon (2D weights)
        lr_1d: learning rate for AdamW (biases, 1D params)
        momentum: momentum factor for Muon
        weight_decay: decoupled weight decay
        ns_steps: Newton-Schulz iterations
    """

    def __init__(
        self,
        params,
        lr: float = 0.02,
        lr_1d: float = 3e-4,
        momentum: float = 0.95,
        weight_decay: float = 1e-3,
        ns_steps: int = 5,
    ):
        params = list(params)
        # Split into >=2D (Muon) and 1D (AdamW) groups
        # Conv weights (4D) get reshaped to 2D for orthogonalization
        params_muon = [p for p in params if p.ndim >= 2]
        params_1d = [p for p in params if p.ndim < 2]

        self.muon_params = params_muon
        self.adamw_params = params_1d
        self.lr = lr
        self.lr_1d = lr_1d
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.ns_steps = ns_steps

        # Muon momentum buffers (kept on CPU — orthogonalization runs on CPU)
        self.muon_buf = [torch.zeros_like(p, device='cpu') for p in params_muon]

        # AdamW state for 1D params (on CPU — updates run on CPU)
        self.adamw_m = [torch.zeros_like(p, device='cpu') for p in params_1d]
        self.adamw_v = [torch.zeros_like(p, device='cpu') for p in params_1d]
        self.adamw_beta1 = 0.9
        self.adamw_beta2 = 0.999
        self.adamw_eps = 1e-8

        self.step_count = 0

    @property
    def param_groups(self):
        """Compatibility with lr scheduling."""
        return [{"lr": self.lr}, {"lr": self.lr_1d}]

    def set_lr(self, lr: float):
        self.lr = lr
        self.lr_1d = lr * 0.015  # scale 1D lr proportionally

    def zero_grad(self, set_to_none: bool = True):
        for p in self.muon_params + self.adamw_params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    def step(self):
        self.step_count += 1
        bias_correction1 = 1.0 - self.adamw_beta1 ** self.step_count
        bias_correction2 = 1.0 - self.adamw_beta2 ** self.step_count

        # ── Muon update for >=2D weights ──────────────────────────────
        # DirectML has ~3-5ms sync latency per GPU↔CPU boundary.
        # Strategy: move everything to CPU, do ALL work on CPU, copy back once.
        # This gives exactly 1 sync (grads+params→CPU) + 1 sync (params→GPU).
        has_grads = [(i, p) for i, p in enumerate(self.muon_params) if p.grad is not None]
        if has_grads:
            # 1. Concat all grads AND all params on GPU, then 2 .cpu() calls total
            flat_grads = torch.cat([p.grad.detach().reshape(-1) for _, p in has_grads])
            flat_params = torch.cat([p.data.detach().reshape(-1) for _, p in has_grads])
            flat_grads_cpu = flat_grads.cpu()   # sync 1
            flat_params_cpu = flat_params.cpu()  # sync 2

            # 2. All optimizer work on CPU (no GPU access)
            offset_g = 0
            offset_p = 0
            new_params_flat = []
            for i, p in has_grads:
                numel = p.numel()
                g_cpu = flat_grads_cpu[offset_g:offset_g + numel].reshape(p.shape).float()
                p_cpu = flat_params_cpu[offset_p:offset_p + numel].reshape(p.shape).float()
                offset_g += numel
                offset_p += numel
                buf = self.muon_buf[i]  # on CPU
                buf.mul_(self.momentum).add_(g_cpu)
                orig_shape = buf.shape
                buf_2d = buf.reshape(orig_shape[0], -1)
                ortho = zeropower_via_svd(buf_2d)
                ortho = ortho.reshape(orig_shape)
                if self.weight_decay > 0:
                    p_cpu.mul_(1.0 - self.lr * self.weight_decay)
                p_cpu.add_(ortho, alpha=-self.lr)
                new_params_flat.append(p_cpu.reshape(-1))

            # 3. Single concat → single .to(device) → copy into params
            flat_new = torch.cat(new_params_flat)
            flat_new_gpu = flat_new.to(has_grads[0][1].device)  # sync 3 (only transfer back)
            offset = 0
            for p in [p for _, p in has_grads]:
                numel = p.numel()
                p.data.copy_(flat_new_gpu[offset:offset + numel].reshape(p.shape))
                offset += numel

        # ── AdamW update for 1D params (biases) ───────────────────────
        # Also on CPU to avoid DirectML addcdiv_ fallback
        has_1d_grads = [(i, p) for i, p in enumerate(self.adamw_params) if p.grad is not None]
        if has_1d_grads:
            flat_1d_grads = torch.cat([p.grad.detach().reshape(-1) for _, p in has_1d_grads]).cpu()
            flat_1d_params = torch.cat([p.data.detach().reshape(-1) for _, p in has_1d_grads]).cpu()
            offset_g = 0
            offset_p = 0
            new_1d_flat = []
            for i, p in has_1d_grads:
                numel = p.numel()
                g = flat_1d_grads[offset_g:offset_g + numel].float()
                p_cpu = flat_1d_params[offset_p:offset_p + numel].float()
                offset_g += numel
                offset_p += numel
                m = self.adamw_m[i]
                v = self.adamw_v[i]
                m.mul_(self.adamw_beta1).add_(g, alpha=1 - self.adamw_beta1)
                v.mul_(self.adamw_beta2).addcmul_(g, g, value=1 - self.adamw_beta2)
                m_hat = m / bias_correction1
                v_hat = v / bias_correction2
                if self.weight_decay > 0:
                    p_cpu.mul_(1.0 - self.lr_1d * self.weight_decay)
                p_cpu.addcdiv_(m_hat, v_hat.sqrt().add_(self.adamw_eps), value=-self.lr_1d)
                new_1d_flat.append(p_cpu)
            flat_new_1d = torch.cat(new_1d_flat)
            flat_new_1d_gpu = flat_new_1d.to(has_1d_grads[0][1].device)
            offset = 0
            for p in [p for _, p in has_1d_grads]:
                numel = p.numel()
                p.data.copy_(flat_new_1d_gpu[offset:offset + numel].reshape(p.shape))
                offset += numel

    def clip_grad_norm(self, max_norm: float):
        """Clip gradient norm across all parameters.

        Computes on CPU to avoid DirectML sync overhead. Gradients are tiny
        summaries (just norms), not full tensors.
        """
        total_sq = 0.0
        for p in self.muon_params + self.adamw_params:
            if p.grad is not None:
                total_sq += p.grad.data.float().pow(2).sum().item()
        total_norm = math.sqrt(total_sq)
        clip_coef = max_norm / (total_norm + 1e-6)
        if clip_coef < 1.0:
            for p in self.muon_params + self.adamw_params:
                if p.grad is not None:
                    p.grad.data.mul_(clip_coef)
        return total_norm
