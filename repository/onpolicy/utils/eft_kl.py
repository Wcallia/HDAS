# -*- coding: utf-8 -*-
"""P14 training-time teacher KL: D_KL(pi_EFT || pi_theta).

Teacher logits are the same legal-action scores as the frozen EFT prior:
    prior(a) = -lambda * EFT(a)  for legal finite EFT, else -1e10
    (fallback row: 0 on the cached rule fallback, -1e10 elsewhere).
pi_EFT = softmax(prior). Illegal actions therefore have (numerically) zero
teacher and policy mass after the shared legal mask.

This module does not change environment bind / step / execute.
"""
from __future__ import annotations

import torch


BACKGROUND_JOB_CYCLES = 3.0e9


def _as_mask(sample_mask, n_rows, device, dtype):
    if sample_mask is None:
        return torch.ones((n_rows, 1), device=device, dtype=dtype)
    mask = sample_mask
    if not torch.is_tensor(mask):
        mask = torch.as_tensor(mask)
    mask = mask.to(device=device, dtype=dtype)
    mask = mask.reshape(n_rows, -1)
    if mask.shape[1] != 1:
        mask = mask[:, :1]
    return mask


def mean_kl_from_logits(p_logits, q_logits, sample_mask=None):
    """Mean D_KL(softmax(p_logits) || softmax(q_logits)) over masked rows.

    Computed in float64. Rows with a zero mask do not enter the mean.
    If every mask is zero the result is 0 (finite).
    """
    p_logits = p_logits.to(dtype=torch.float64)
    q_logits = q_logits.to(dtype=torch.float64)
    if p_logits.shape != q_logits.shape:
        raise ValueError('teacher/policy logit shapes %s vs %s' % (
            tuple(p_logits.shape), tuple(q_logits.shape)))
    log_p = torch.log_softmax(p_logits, dim=-1)
    log_q = torch.log_softmax(q_logits, dim=-1)
    kl = (torch.exp(log_p) * (log_p - log_q)).sum(dim=-1, keepdim=True)
    mask = _as_mask(sample_mask, kl.shape[0], kl.device, kl.dtype)
    denom = mask.sum()
    if float(denom.item()) <= 0.0:
        return kl.sum() * 0.0
    return (kl * mask).sum() / denom


def mean_kl_teacher_uniform(teacher_logits, available_actions, sample_mask=None):
    """Mean D_KL(pi_EFT || U_legal) over masked rows.

    U_legal is uniform on actions with a legal mask bit and a finite teacher
    logit above the illegal filler (-1e10). This is the P14 beta-calibration
    scale; it does not depend on pi_theta.
    """
    teacher_logits = teacher_logits.to(dtype=torch.float64)
    if available_actions is None:
        legal = torch.ones_like(teacher_logits, dtype=torch.bool)
    else:
        avail = available_actions
        if not torch.is_tensor(avail):
            avail = torch.as_tensor(avail)
        avail = avail.to(device=teacher_logits.device).reshape(teacher_logits.shape)
        legal = avail > 0
    legal = legal & torch.isfinite(teacher_logits) & (teacher_logits > -1e9)
    u_logits = torch.where(
        legal,
        torch.zeros_like(teacher_logits),
        torch.full_like(teacher_logits, -1e10),
    )
    return mean_kl_from_logits(teacher_logits, u_logits, sample_mask)


def policy_illegal_mass(policy_logits, available_actions):
    """Sum of softmax(policy) on illegal actions, per row (float64)."""
    logits = policy_logits.to(dtype=torch.float64)
    probs = torch.softmax(logits, dim=-1)
    if available_actions is None:
        return torch.zeros(logits.shape[0], dtype=torch.float64, device=logits.device)
    avail = available_actions
    if not torch.is_tensor(avail):
        avail = torch.as_tensor(avail)
    avail = avail.to(device=logits.device).reshape(logits.shape)
    illegal = avail <= 0
    return (probs * illegal.to(dtype=probs.dtype)).sum(dim=-1)


def teacher_illegal_mass(teacher_logits, available_actions):
    return policy_illegal_mass(teacher_logits, available_actions)
