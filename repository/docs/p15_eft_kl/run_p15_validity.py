# -*- coding: utf-8 -*-
"""P15 validity checks. Must pass before 8k training and before 22001 eval.

Reads the frozen beta from docs/p15_eft_kl/calibration_result.json (ef11b9c).
Uses a throwaway training-generator rollout (seed 21911, 200 slots, CPU).
Never reads or writes 20001, 21001, 22001, 23001, or 19001 as a performance
set; never opens those frozen_traces. Short training (1200 slots, seed 1, CPU)
writes only under p15_eft_kl_20261113/short_run. Stop on first failure; record
exit code and log tail. Real-task vs background KL is recorded as an
observation and is not an extra pass/fail gate.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
import copy
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103")
DATA = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024")
P15 = DATA / "p15_eft_kl_20261113"
LAMBDA = 6.978305848598663
PY = r"E:\project\504.74\HDAS_20261021\HDAS_20261021\.venv_hdas\Scripts\python.exe"
OUT_SR = P15 / "short_run" / "s1_1200"
LOGDIR = P15 / "logs" / "validity"
PARITY = P15 / "validity"
DOCS = ROOT / "docs" / "p15_eft_kl"
GEN_SEED = 21911
EXPECTED_BETA = 0.020537156734731235
FORBIDDEN_MARKERS = (
    "settingC_20001", "settingC_21001", "settingC_22001", "settingC_23001",
    "evals_8k_20001", "evals_8k_21001", "evals_8k_22001", "evals_8k_23001",
)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
os.environ["PYTHONPATH"] = str(ROOT)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["P1_SKIP_ROLLOUT_DUMP"] = "1"
if os.environ.get("CUDA_VISIBLE_DEVICES", "x").strip() == "":
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)

from presets import expand
from revision_experiment import config_flags
from check_critic_consistency import build, rollout
from onpolicy.utils.eft_kl import (
    mean_kl_from_logits, teacher_illegal_mass, policy_illegal_mass,
)


def load_beta():
    p = DOCS / "calibration_result.json"
    if not p.is_file():
        raise RuntimeError("calibration_result.json missing; run calibrate_beta.py first")
    rec = json.loads(p.read_text(encoding="utf-8"))
    if not rec.get("pass"):
        raise RuntimeError("calibration did not pass; refusing validity")
    beta = float(rec["beta"])
    if not (beta > 0.0) or not math.isfinite(beta):
        raise RuntimeError("invalid frozen beta %r" % (beta,))
    if abs(beta - EXPECTED_BETA) > 0.0 and abs(beta - EXPECTED_BETA) > 1e-18:
        # exact frozen value from ef11b9c; refuse a different file
        if abs(beta - EXPECTED_BETA) > 1e-15:
            raise RuntimeError("calibration beta %r is not the frozen P15 value %r" % (beta, EXPECTED_BETA))
    return beta, rec


def env_flag_str(beta):
    return (
        "--c0_r1_protocol --c0_r1_arrival_horizon 200 --gamma 1.0 "
        "--c0_r1_save_every_slots 2000 --cloud_max_concurrency 2 --train_scenario_mix "
        "--eft_fixed_prior --eft_fixed_prior_scale 6.978305848598663 --eft_kl_beta %s" % beta
    )


def log(m):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + m
    print(line, flush=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    with open(LOGDIR / "validity.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def last_layer_tensors(actor):
    out = {}
    for name in ("act.action_out.linear.weight", "act.action_out.linear.bias",
                 "p12_meta_head.2.weight", "p12_meta_head.2.bias",
                 "heft_residual_head.2.weight", "heft_residual_head.2.bias"):
        for n, p in actor.named_parameters():
            if n == name:
                out[n] = p.detach().cpu().clone()
    return out


def tensor_l2(t):
    return float(t.detach().float().pow(2).sum().sqrt().item())



def refuse_forbidden(path):
    s = str(path).replace("\\", "/")
    for tok in FORBIDDEN_MARKERS:
        if tok in s:
            raise RuntimeError("refusing to touch reserved/eval path: %s" % s)


def per_row_kl(teacher, logits):
    p_logits = teacher.to(dtype=torch.float64)
    q_logits = logits.to(dtype=torch.float64)
    log_p = torch.log_softmax(p_logits, dim=-1)
    log_q = torch.log_softmax(q_logits, dim=-1)
    return (torch.exp(log_p) * (log_p - log_q)).sum(dim=-1)


def classify_real_vs_background(buf, n_rows):
    """Classify stored decision rows as real DAG task vs background.

    Primary signal: dag_node_mask sum > 0 (bound DAG subtask encoded at
    capture time). If that tensor is absent, fall back to any of
    is_critical, is_compute_intensive, or placement_cost_feat rem_ratio > 0.
    Rows with no such evidence are recorded as background (no bound DAG).
    This is an observation, not a gate.
    """
    ctx_seq = buf.actor_context
    label = np.full((n_rows,), "background", dtype=object)
    rule = "no_dag_evidence_means_background"
    used = None
    if ctx_seq and "dag_node_mask" in ctx_seq:
        mask = np.asarray(ctx_seq["dag_node_mask"])
        # stored (episode_length, n_env, 20) or already including last step
        if mask.ndim >= 2:
            # buffer actor_context is [step, ...]; flat_actor_context uses all steps
            flat = mask.reshape(-1, mask.shape[-1])
            # evaluate_actions below uses obs[:-1], so align to T=episode_length rows
            if flat.shape[0] != n_rows:
                # typical: stored length episode_length, obs used [:-1] is also episode_length
                if flat.shape[0] > n_rows:
                    flat = flat[:n_rows]
                elif flat.shape[0] < n_rows:
                    raise RuntimeError("dag_node_mask rows %d != %d" % (flat.shape[0], n_rows))
            is_real = flat.sum(axis=1) > 0
            label = np.where(is_real, "real_task", "background")
            used = "dag_node_mask_sum>0"
            rule = "dag_node_mask_sum>0 => real_task, else background"
    elif ctx_seq:
        flags = []
        if "is_critical" in ctx_seq:
            flags.append(np.asarray(ctx_seq["is_critical"]).reshape(-1)[:n_rows] > 0)
        if "is_compute_intensive" in ctx_seq:
            flags.append(np.asarray(ctx_seq["is_compute_intensive"]).reshape(-1)[:n_rows] > 0)
        if "placement_cost_feat" in ctx_seq:
            feat = np.asarray(ctx_seq["placement_cost_feat"])
            rem = feat.reshape(-1, feat.shape[-2], feat.shape[-1])[:n_rows, 0, -1]
            flags.append(rem > 0)
        if flags:
            is_real = flags[0]
            for f in flags[1:]:
                is_real = np.logical_or(is_real, f)
            label = np.where(is_real, "real_task", "background")
            used = "critical_or_compute_or_rem_ratio"
            rule = "union of is_critical, is_compute_intensive, rem_ratio>0 => real_task"
        else:
            used = "no_context_keys"
            rule = "no classifier keys; all rows recorded as background (limitation)"
    else:
        used = "no_actor_context"
        rule = "no actor_context; all rows recorded as background (limitation)"
    return label, rule, used


def constraint_mass_by_kind(trainer, buf, aid):
    avail = None if buf.available_actions is None else buf.available_actions[:-1].reshape(-1, *buf.available_actions.shape[2:])
    ctx = buf.flat_actor_context()
    ev, _ = trainer.policy.actor.evaluate_actions(
        buf.obs[:-1].reshape(-1, *buf.obs.shape[2:]),
        buf.rnn_states[0:1].reshape(-1, *buf.rnn_states.shape[2:]),
        buf.actions.reshape(-1, *buf.actions.shape[2:]),
        buf.masks[:-1].reshape(-1, *buf.masks.shape[2:]),
        avail,
        buf.active_masks[:-1].reshape(-1, *buf.active_masks.shape[2:]),
        **ctx,
    )
    logits = trainer.policy.actor._last_masked_logits
    if logits is None:
        logits = getattr(trainer.policy.actor.act, "_last_masked_logits", None)
    teacher = trainer.policy.actor._fixed_eft_prior_scores(
        logits, ctx.get("eft", None), avail, ctx.get("eft_fallback_action", None),
    )
    kl_row = per_row_kl(teacher, logits).detach().cpu().numpy().reshape(-1)
    am = np.asarray(buf.active_masks[:-1]).reshape(-1)
    n_rows = kl_row.shape[0]
    if am.shape[0] != n_rows:
        am = am[:n_rows]
    labels, rule, used = classify_real_vs_background(buf, n_rows)
    rec = {"agent": aid, "classifier": used, "rule": rule, "n_rows": int(n_rows)}
    for kind in ("real_task", "background"):
        sel = (labels == kind) & (am > 0) & np.isfinite(kl_row)
        rec[kind] = {
            "n_active": int(sel.sum()),
            "mean_kl": float(kl_row[sel].mean()) if sel.any() else None,
            "sum_kl": float(kl_row[sel].sum()) if sel.any() else 0.0,
            "finite": bool(np.isfinite(kl_row[sel]).all()) if sel.any() else True,
        }
    return rec



def actor_grad_l2_and_critic_touched(trainer):
    actor_tot = 0.0
    actor_n = 0
    actor_finite = True
    for p in trainer.policy.actor.parameters():
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            actor_finite = False
        actor_tot += float(p.grad.detach().pow(2).sum().item())
        actor_n += 1
    critic_n = 0
    critic_any = False
    for p in trainer.policy.critic.parameters():
        if p.grad is None:
            continue
        critic_n += 1
        if float(p.grad.detach().abs().sum().item()) > 0.0:
            critic_any = True
    return actor_tot ** 0.5, actor_n, actor_finite, critic_n, critic_any


def measure_actor_only_term_grads(runner):
    """On a single minibatch after compute(), backward L_PPO_policy and unscaled
    KL separately on actor parameters only, no optimizer step. Copies are not
    required because grads are zeroed and runner.train() follows.
    """
    from onpolicy.algorithms.utils.util import check
    from onpolicy.utils.eft_kl import mean_kl_from_logits
    trainer = runner.trainer[0]
    buf = runner.buffer[0]
    if trainer._use_popart or trainer._use_valuenorm:
        advantages = buf.returns[:-1] - trainer.value_normalizer.denormalize(buf.value_preds[:-1])
    else:
        advantages = buf.returns[:-1] - buf.value_preds[:-1]
    advantages_copy = advantages.copy()
    advantages_copy[buf.active_masks[:-1] == 0.0] = np.nan
    mean_advantages = np.nanmean(advantages_copy)
    std_advantages = np.nanstd(advantages_copy)
    advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)
    if trainer._use_recurrent_policy:
        gen = buf.recurrent_generator(advantages, trainer.num_mini_batch, trainer.data_chunk_length)
    elif trainer._use_naive_recurrent:
        gen = buf.naive_recurrent_generator(advantages, trainer.num_mini_batch)
    else:
        gen = buf.feed_forward_generator(advantages, trainer.num_mini_batch)
    sample = next(iter(gen))
    critic_extra = {}
    if len(sample) > 0 and isinstance(sample[-1], dict):
        critic_extra = {k: v for k, v in sample[-1].items() if v is not None}
        sample = sample[:-1]
    share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
        value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
        adv_targ, available_actions_batch = sample[:12]
    old_action_log_probs_batch = check(old_action_log_probs_batch).to(**trainer.tpdv)
    adv_targ = check(adv_targ).to(**trainer.tpdv)
    active_masks_batch = check(active_masks_batch).to(**trainer.tpdv)
    decision_masks_batch = critic_extra.pop("decision_masks", None)
    if decision_masks_batch is not None:
        decision_masks_batch = check(decision_masks_batch).to(**trainer.tpdv)
    if trainer._p1_actor_decision_mask and decision_masks_batch is not None:
        actor_masks_batch = active_masks_batch * decision_masks_batch
    else:
        actor_masks_batch = active_masks_batch
    actor = trainer.policy.actor
    prev_cap = bool(getattr(actor.act, "_capture_masked_logits", False))
    actor.act._capture_masked_logits = True
    try:
        values, action_log_probs, dist_entropy = trainer.policy.evaluate_actions(
            share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch,
            actions_batch, masks_batch, available_actions_batch, active_masks_batch,
            **critic_extra,
        )
        logits = getattr(actor, "_last_masked_logits", None)
        if logits is None:
            logits = getattr(actor.act, "_last_masked_logits", None)
        teacher = actor._fixed_eft_prior_scores(
            logits, critic_extra.get("eft", None), available_actions_batch,
            critic_extra.get("eft_fallback_action", None),
        )
        imp_weights = torch.exp(action_log_probs - old_action_log_probs_batch)
        surr1 = imp_weights * adv_targ
        surr2 = torch.clamp(imp_weights, 1.0 - trainer.clip_param, 1.0 + trainer.clip_param) * adv_targ
        if trainer._use_policy_active_masks or trainer._p1_actor_decision_mask:
            denom = actor_masks_batch.sum().clamp(min=1.0)
            policy_action_loss = (-torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True) * actor_masks_batch).sum() / denom
        else:
            policy_action_loss = -torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True).mean()
        kl = mean_kl_from_logits(teacher, logits, actor_masks_batch)
    finally:
        actor.act._capture_masked_logits = prev_cap

    def _one(term, name):
        trainer.policy.actor_optimizer.zero_grad()
        trainer.policy.critic.zero_grad()
        term.backward(retain_graph=True)
        g, n, finite, cn, cany = actor_grad_l2_and_critic_touched(trainer)
        trainer.policy.actor_optimizer.zero_grad()
        trainer.policy.critic.zero_grad()
        return {
            "name": name,
            "value": float(term.detach().cpu().item()) if torch.isfinite(term).all() else float("nan"),
            "g_actor": g,
            "n_actor_params_with_grad": n,
            "actor_grad_finite": finite,
            "critic_params_with_grad": cn,
            "critic_grad_any_nonzero": cany,
        }

    ppo = _one(policy_action_loss, "L_PPO_policy")
    klr = _one(kl, "unscaled_KL")
    rec = {
        "L_PPO_policy": ppo,
        "KL": klr,
        "mask_sum": float(actor_masks_batch.sum().detach().cpu().item()),
        "pass": bool(
            ppo["actor_grad_finite"] and klr["actor_grad_finite"]
            and math.isfinite(ppo["g_actor"]) and math.isfinite(klr["g_actor"])
            and ppo["n_actor_params_with_grad"] > 0 and klr["n_actor_params_with_grad"] > 0
            and (not ppo["critic_grad_any_nonzero"]) and (not klr["critic_grad_any_nonzero"])
            and math.isfinite(ppo["value"]) and math.isfinite(klr["value"])
        ),
    }
    return rec


def write_validity_md(out):
    first = out.get("first") or {}
    sr = out.get("short_run") or {}
    cons = first.get("constraint_mass_by_kind") or {}
    lines = [
        "# P15 validity report",
        "",
        "- Result: **%s**" % ("pass" if out.get("pass") else "FAIL"),
        "- Time wall: %.1f s (Asia/Shanghai clock in logs)" % float(out.get("dt_sec") or 0),
        "- Frozen beta: %.16g (calibration commit ef11b9c)" % float(out.get("beta") or 0),
        "- Generator for mask/log-prob/KL checks: training seed %s, 200 slots, CPU (no eval traces opened)" % out.get("generator_seed"),
        "",
        "## Checks (items 1-5 are gates)",
        "",
        "1. Legal-action mask: illegal_ok=%s. %s" % (first.get("illegal_mass_ok"), "Pass." if first.get("illegal_mass_ok") else "FAIL."),
        "2. Infer vs evaluate_actions log-prob: max abs diff = %s (threshold 1e-5). missing EFT raises=%s. %s" % (
            first.get("max_abs_logp_infer_vs_evaluate"), first.get("missing_eft_raises"),
            "Pass." if first.get("logp_aligned") and first.get("missing_eft_raises") else "FAIL."),
        "3. Actor-only finite grads for KL and L_PPO_policy (critic grads must be zero on these backwards); short update on the work copy moves last-layer weights. actor_only_pass=%s first_update_moved=%s." % (
            (first.get("actor_only_term_grads") or {}).get("pass"), first.get("first_update_any_last_layer_changed")),
        "4. Numerical stability: kl_finite=%s first_update_eft_kl_finite=%s." % (first.get("kl_finite"), first.get("first_update_eft_kl_finite")),
        "5. Short training seed 1, 1200 env slots, CPU: exit=%s finite=%s eft_kl_any_positive=%s wall=%.1fs." % (
            sr.get("exit_code"), sr.get("pass"), sr.get("eft_kl_any_positive"), float(sr.get("dt_sec") or 0)),
        "",
        "## Observation (not a gate): real-task vs background constraint mass",
        "",
        "- Classifier: %s" % ("; ".join(cons.get("classifier_rules") or [])),
        "- Real-task active rows: n=%s mean KL=%s" % (cons.get("real_task_n_active"), cons.get("real_task_mean_kl_pooled")),
        "- Background active rows: n=%s mean KL=%s" % (cons.get("background_n_active"), cons.get("background_mean_kl_pooled")),
        "",
        "20001-20020, 21001-21020, 22001-22020, and 23001-23020 were not created or opened.",
        "",
    ]
    text = "\n".join(lines)
    (PARITY / "VALIDITY_REPORT.md").write_text(text, encoding="utf-8")
    (DOCS / "VALIDITY_REPORT.md").write_text(text, encoding="utf-8")


def check_masks_logprob_kl_grads(beta):
    work = PARITY / "tmp_first_update"
    refuse_forbidden(work)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    flags = config_flags("full", GEN_SEED, 200) + expand("settingC", env_flag_str(beta)).split()
    args, runner = build(flags, run_dir=str(work), device="cpu")
    assert bool(args.eft_fixed_prior)
    assert abs(float(args.eft_kl_beta) - beta) < 1e-12
    actor0 = runner.trainer[0].policy.actor
    if abs(float(actor0._eft_fixed_prior_scale) - LAMBDA) > 1e-12:
        raise RuntimeError("lambda is %r, expected %r" % (actor0._eft_fixed_prior_scale, LAMBDA))
    zchk = {n: float(t.abs().max()) for n, t in last_layer_tensors(actor0).items()}
    if any(v != 0.0 for v in zchk.values()):
        raise RuntimeError("P15 last layers not zero at init: %s" % zchk)

    log("rollout for mask / logprob / KL-grad checks")
    rollout(runner)

    diffs = []
    missing_raises = False
    missing_msg = ""
    illegal = []
    kl_finite = []
    for aid, trainer in enumerate(runner.trainer):
        buf = runner.buffer[aid]
        avail = None if buf.available_actions is None else buf.available_actions[:-1].reshape(-1, *buf.available_actions.shape[2:])
        ctx = buf.flat_actor_context()
        stored = torch.as_tensor(buf.action_log_probs.reshape(-1, *buf.action_log_probs.shape[2:]))
        ev, _ = trainer.policy.actor.evaluate_actions(
            buf.obs[:-1].reshape(-1, *buf.obs.shape[2:]),
            buf.rnn_states[0:1].reshape(-1, *buf.rnn_states.shape[2:]),
            buf.actions.reshape(-1, *buf.actions.shape[2:]),
            buf.masks[:-1].reshape(-1, *buf.masks.shape[2:]),
            avail,
            buf.active_masks[:-1].reshape(-1, *buf.active_masks.shape[2:]),
            **ctx,
        )
        ev = ev.detach().cpu()
        stored_t = stored.reshape_as(ev).float()
        diffs.append(float((stored_t - ev.float()).abs().max()))
        logits = trainer.policy.actor._last_masked_logits
        if logits is None:
            logits = getattr(trainer.policy.actor.act, "_last_masked_logits", None)
        if logits is None:
            raise RuntimeError("agent %d: no stashed logits after evaluate_actions" % aid)
        teacher = trainer.policy.actor._fixed_eft_prior_scores(
            logits, ctx.get("eft", None), avail, ctx.get("eft_fallback_action", None),
        )
        t_ill = float(teacher_illegal_mass(teacher, avail).max().item()) if avail is not None else 0.0
        p_ill = float(policy_illegal_mass(logits, avail).max().item()) if avail is not None else 0.0
        am = torch.as_tensor(buf.active_masks[:-1].reshape(-1, *buf.active_masks.shape[2:]))
        kl = mean_kl_from_logits(teacher, logits, am)
        kl_finite.append(bool(torch.isfinite(kl).all().item()) and math.isfinite(float(kl.detach().cpu().item())))
        illegal.append({"agent": aid, "teacher_illegal_max": t_ill, "policy_illegal_max": p_ill})
        if aid == 0:
            ctx_bad = dict(ctx)
            ctx_bad.pop("eft", None)
            try:
                trainer.policy.actor.evaluate_actions(
                    buf.obs[:-1].reshape(-1, *buf.obs.shape[2:]),
                    buf.rnn_states[0:1].reshape(-1, *buf.rnn_states.shape[2:]),
                    buf.actions.reshape(-1, *buf.actions.shape[2:]),
                    buf.masks[:-1].reshape(-1, *buf.masks.shape[2:]),
                    avail,
                    buf.active_masks[:-1].reshape(-1, *buf.active_masks.shape[2:]),
                    **ctx_bad,
                )
            except RuntimeError as e:
                missing_raises = "eft" in str(e).lower() or "missing" in str(e).lower()
                missing_msg = str(e)
            else:
                missing_raises = False
                missing_msg = "did not raise"

    max_abs = max(diffs) if diffs else float("inf")
    illegal_ok = all(r["teacher_illegal_max"] < 1e-8 and r["policy_illegal_max"] < 1e-8 for r in illegal)
    log("logprob max_abs=%s illegal_ok=%s kl_finite=%s" % (max_abs, illegal_ok, all(kl_finite)))

    constraint_by_kind = []
    for aid, trainer in enumerate(runner.trainer):
        rec = constraint_mass_by_kind(trainer, runner.buffer[aid], aid)
        constraint_by_kind.append(rec)
        log("constraint agent=%d rule=%s real_n=%s real_mean_kl=%s bg_n=%s bg_mean_kl=%s" % (
            aid, rec["classifier"], rec["real_task"]["n_active"], rec["real_task"]["mean_kl"],
            rec["background"]["n_active"], rec["background"]["mean_kl"],
        ))
    constraint_summary = {
        "real_task_n_active": int(sum(r["real_task"]["n_active"] for r in constraint_by_kind)),
        "background_n_active": int(sum(r["background"]["n_active"] for r in constraint_by_kind)),
        "real_task_mean_kl_pooled": None,
        "background_mean_kl_pooled": None,
        "classifier_rules": sorted({r["rule"] for r in constraint_by_kind}),
        "observation_only": True,
    }
    def _pool(kind):
        nums, dens = 0.0, 0
        for r in constraint_by_kind:
            n = r[kind]["n_active"]
            m = r[kind]["mean_kl"]
            if n and m is not None:
                nums += m * n
                dens += n
        return (nums / dens) if dens else None
    constraint_summary["real_task_mean_kl_pooled"] = _pool("real_task")
    constraint_summary["background_mean_kl_pooled"] = _pool("background")
    constraint_summary["per_agent"] = constraint_by_kind

    # At exact zero-init, pi_theta = pi_EFT so KL is 0 and its gradient is
    # also 0 (minimum). That is recorded, not treated as a failure. Gradients
    # and 'KL enters PPO' are checked on a separate copy after a small
    # parameter perturbation, and again after one real PPO update.
    def _drop_graph(actor):
        actor._last_masked_logits = None
        if hasattr(actor, 'act'):
            actor.act._last_masked_logits = None
    for tr in runner.trainer:
        _drop_graph(tr.policy.actor)
    trainer0 = runner.trainer[0]
    buf = runner.buffer[0]
    avail = None if buf.available_actions is None else buf.available_actions[:-1].reshape(-1, *buf.available_actions.shape[2:])
    ctx = buf.flat_actor_context()
    am = torch.as_tensor(buf.active_masks[:-1].reshape(-1, *buf.active_masks.shape[2:]))

    def _kl_of(actor):
        ev, _ = actor.evaluate_actions(
            buf.obs[:-1].reshape(-1, *buf.obs.shape[2:]),
            buf.rnn_states[0:1].reshape(-1, *buf.rnn_states.shape[2:]),
            buf.actions.reshape(-1, *buf.actions.shape[2:]),
            buf.masks[:-1].reshape(-1, *buf.masks.shape[2:]),
            avail,
            buf.active_masks[:-1].reshape(-1, *buf.active_masks.shape[2:]),
            **ctx,
        )
        logits = actor._last_masked_logits
        if logits is None:
            logits = getattr(actor.act, '_last_masked_logits', None)
        teacher = actor._fixed_eft_prior_scores(
            logits, ctx.get('eft', None), avail, ctx.get('eft_fallback_action', None),
        )
        kl = mean_kl_from_logits(teacher, logits, am.to(device=logits.device))
        return kl, ev

    def _grad_l2(actor):
        out = {}
        any_g = False
        for n, p in actor.named_parameters():
            if p.grad is None:
                continue
            g = float(p.grad.detach().float().pow(2).sum().sqrt().item())
            if g > 0.0:
                any_g = True
                if any(k in n for k in ('act.action_out', 'p12_meta_head', 'heft_residual')):
                    out[n] = g
        return any_g, out

    clone_init = copy.deepcopy(trainer0.policy.actor)
    clone_init.train()
    kl_init, _ = _kl_of(clone_init)
    kl_init_v = float(kl_init.detach().cpu().item())
    clone_init.zero_grad(set_to_none=True)
    kl_init.backward()
    init_any, init_l2 = _grad_l2(clone_init)
    log('init KL=%s grad_any=%s (expected near 0)' % (kl_init_v, init_any))

    clone = copy.deepcopy(trainer0.policy.actor)
    clone.train()
    with torch.no_grad():
        for n, p in clone.named_parameters():
            if any(k in n for k in ('act.action_out.linear', 'p12_meta_head.2', 'heft_residual_head.2')):
                p.add_(0.05)
    kl_pert, _ = _kl_of(clone)
    kl_pert_v = float(kl_pert.detach().cpu().item())
    clone.zero_grad(set_to_none=True)
    (beta * kl_pert.to(dtype=torch.float32)).backward()
    any_grad, grad_l2 = _grad_l2(clone)
    log('perturbed KL=%s KL-only backward any_grad=%s last_layer=%s' % (kl_pert_v, any_grad, grad_l2))

    # Same batch: grads of (surrogate-free) beta*KL must be present in a
    # second copy that also receives a dummy PPO-like backward through the
    # same graph used by ppo_update (log-probs). Compare two copies of the
    # perturbed actor: one backward on evaluate_actions logp.mean(), one on
    # logp.mean() + beta*KL; last-layer grads must differ.
    clone_a = copy.deepcopy(trainer0.policy.actor)
    clone_b = copy.deepcopy(trainer0.policy.actor)
    with torch.no_grad():
        for src, dsts in ((clone, (clone_a, clone_b)),):
            sd = src.state_dict()
            for d in dsts:
                d.load_state_dict(sd)
                d.train()
    def _logp_and_kl(actor):
        ev, ent = actor.evaluate_actions(
            buf.obs[:-1].reshape(-1, *buf.obs.shape[2:]),
            buf.rnn_states[0:1].reshape(-1, *buf.rnn_states.shape[2:]),
            buf.actions.reshape(-1, *buf.actions.shape[2:]),
            buf.masks[:-1].reshape(-1, *buf.masks.shape[2:]),
            avail,
            buf.active_masks[:-1].reshape(-1, *buf.active_masks.shape[2:]),
            **ctx,
        )
        logits = actor._last_masked_logits
        teacher = actor._fixed_eft_prior_scores(
            logits, ctx.get('eft', None), avail, ctx.get('eft_fallback_action', None),
        )
        kl = mean_kl_from_logits(teacher, logits, am.to(device=logits.device))
        return ev, kl
    ev_a, kl_a = _logp_and_kl(clone_a)
    ev_b, kl_b = _logp_and_kl(clone_b)
    clone_a.zero_grad(set_to_none=True)
    ev_a.mean().backward()
    clone_b.zero_grad(set_to_none=True)
    (ev_b.mean() + (kl_b.to(dtype=ev_b.dtype) * beta)).backward()
    grad_diff = {}
    grads_differ = False
    for (n_a, p_a), (n_b, p_b) in zip(clone_a.named_parameters(), clone_b.named_parameters()):
        ga = p_a.grad if p_a.grad is not None else torch.zeros_like(p_a)
        gb = p_b.grad if p_b.grad is not None else torch.zeros_like(p_b)
        d = float((ga - gb).detach().float().pow(2).sum().sqrt().item())
        if d > 0.0 and any(k in n_a for k in ('act.action_out', 'p12_meta_head', 'heft_residual')):
            grad_diff[n_a] = d
            grads_differ = True
    log('PPO-like vs PPO+KL last-layer grad diff=%s differ=%s' % (grad_diff, grads_differ))

    for t in runner.trainer:
        t.ppo_epoch = 1
    if hasattr(runner, 'all_args'):
        runner.all_args.ppo_epoch = 1
    before = [last_layer_tensors(tr.policy.actor) for tr in runner.trainer]
    runner.compute()
    actor_term_grads = measure_actor_only_term_grads(runner)
    log("actor-only term grads: %s" % actor_term_grads)
    train_infos = runner.train()
    after = [last_layer_tensors(tr.policy.actor) for tr in runner.trainer]
    deltas = []
    last_names = set(before[0].keys())
    for aid, tr in enumerate(runner.trainer):
        d = {n: tensor_l2(after[aid][n] - before[aid][n]) for n in last_names}
        deltas.append(d)
    eft_kl_logged = [float(info.get('eft_kl', 0) or 0) for info in train_infos]
    # After the first PPO step, pi has moved: KL-only backward on a copy of
    # the updated actor must now produce gradients.
    _drop_graph(runner.trainer[0].policy.actor)
    post = copy.deepcopy(runner.trainer[0].policy.actor)
    post.train()
    kl_post, _ = _kl_of(post)
    kl_post_v = float(kl_post.detach().cpu().item())
    post.zero_grad(set_to_none=True)
    kl_post.backward()
    post_any, post_l2 = _grad_l2(post)
    log('after first PPO: KL=%s grad_any=%s' % (kl_post_v, post_any))
    try:
        runner.envs.close()
        runner.writter.close()
    except Exception:
        pass

    out = {
        'zero_init_last_layer_maxabs': zchk,
        'max_abs_logp_infer_vs_evaluate': max_abs,
        'logp_diff_per_agent': diffs,
        'logp_aligned': bool(max_abs < 1e-5),
        'missing_eft_raises': missing_raises,
        'missing_eft_message': missing_msg,
        'illegal_mass': illegal,
        'illegal_mass_ok': illegal_ok,
        'kl_finite_per_agent': kl_finite,
        'kl_finite': all(kl_finite),
        'kl_at_init': kl_init_v,
        'kl_at_init_grad_any': init_any,
        'kl_perturbed': kl_pert_v,
        'kl_only_backward_any_grad': any_grad,
        'kl_only_backward_last_layer_l2': grad_l2,
        'ppo_vs_ppo_plus_kl_grad_diff': grad_diff,
        'kl_term_changes_grads': bool(grads_differ and kl_pert_v > 0.0),
        'first_update_last_layer_delta_l2': deltas,
        'first_update_any_last_layer_changed': any(any(v > 0 for v in d.values()) for d in deltas),
        'first_update_eft_kl_logged': eft_kl_logged,
        'first_update_eft_kl_finite': all(math.isfinite(x) for x in eft_kl_logged),
        'kl_after_first_ppo': kl_post_v,
        'kl_grad_after_first_ppo': post_any,
        'kl_entered_ppo_update': bool(grads_differ and any_grad and (post_any or kl_post_v > 0.0)),
        'beta': beta,
        'device': 'cpu',
        'generator_seed': GEN_SEED,
        'constraint_mass_by_kind': constraint_summary,
        'actor_only_term_grads': actor_term_grads,
    }
    out['pass'] = bool(
        out['logp_aligned'] and missing_raises and illegal_ok and out['kl_finite']
        and out['kl_only_backward_any_grad'] and out['kl_term_changes_grads']
        and out['first_update_any_last_layer_changed']
        and out['first_update_eft_kl_finite'] and out['kl_entered_ppo_update']
        and actor_term_grads.get('pass', False)
    )
    return out


def run_short_train(beta):
    refuse_forbidden(OUT_SR)
    if OUT_SR.exists():
        bak = OUT_SR.parent / ("_interrupted_" + time.strftime("%Y%m%d_%H%M%S"))
        bak.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(OUT_SR), str(bak))
        log("moved incomplete short_run to %s" % bak)
    OUT_SR.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "KMP_DUPLICATE_LIB_OK": "TRUE", "P1_SKIP_ROLLOUT_DUMP": "1"}
    for k in ("HDAS_DIAG", "HDAS_P10_DECISION_DIAG", "HDAS_LOCAL_MASK", "CUDA_VISIBLE_DEVICES"):
        env.pop(k, None)
    cmd = [
        PY, str(ROOT / "tools" / "revision_experiment.py"), "train",
        "--case", "full", "--seed", "1", "--steps", "1200", "--device", "cpu",
        "--preset", "settingC", "--output", str(OUT_SR),
        "--env_flags", env_flag_str(beta),
    ]
    lg = LOGDIR / "short_run_s1.log"
    log("SHORT_RUN " + " ".join(cmd))
    t0 = time.time()
    with open(lg, "w", encoding="utf-8") as f:
        f.write("CMD " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    tail = "\n".join(lg.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
    if p.returncode != 0:
        log("SHORT_RUN FAIL exit=%s dt=%.1f\n%s" % (p.returncode, dt, tail))
        return {"pass": False, "exit_code": p.returncode, "dt_sec": dt, "tail": tail, "log": str(lg)}
    rows = []
    tj = OUT_SR / "training.jsonl"
    if tj.exists():
        for line in tj.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    losses, kls = [], []
    for r in rows:
        for a in r.get("agents") or []:
            losses.append(float(a.get("policy_loss", 0) or 0))
            if "eft_kl" in a:
                kls.append(float(a.get("eft_kl", 0) or 0))
    finite = all(math.isfinite(x) for x in losses) and all(math.isfinite(x) for x in kls)
    kl_positive = any(x > 0.0 for x in kls)
    out = {
        "pass": bool(p.returncode == 0 and finite and kl_positive),
        "eft_kl_any_positive": kl_positive,
        "exit_code": p.returncode,
        "dt_sec": dt,
        "n_episodes_logged": len(rows),
        "policy_loss_finite": all(math.isfinite(x) for x in losses),
        "eft_kl_finite": all(math.isfinite(x) for x in kls),
        "policy_loss_values": losses,
        "eft_kl_values": kls,
        "short_run_dir": str(OUT_SR),
        "log": str(lg),
    }
    log("SHORT_RUN ok=%s n_ep=%s" % (out["pass"], len(rows)))
    return out


def main():
    PARITY.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        beta, cal = load_beta()
        log("validity start beta=%s generator_seed=%s" % (beta, GEN_SEED))
        first = check_masks_logprob_kl_grads(beta)
        dump(PARITY / "logprob_kl_grads.json", first)
        if not first.get("pass"):
            log("STOP: mask / logprob / KL-grad check failed")
            out = {"pass": False, "first": first, "short_run": None, "dt_sec": time.time() - t0, "beta": beta, "generator_seed": GEN_SEED}
            dump(PARITY / "validity.json", out)
            dump(DOCS / "VALIDITY_REPORT.json", out)
            write_validity_md(out)
            return 2
        sr = run_short_train(beta)
        out = {"pass": bool(sr.get("pass")) and first["pass"], "first": first, "short_run": sr,
               "dt_sec": time.time() - t0, "beta": beta, "generator_seed": GEN_SEED,
               "calibration_git": cal.get("git_commit"), "prereg": "371b917",
               "calibration_commit": "ef11b9c"}
        dump(PARITY / "validity.json", out)
        dump(DOCS / "VALIDITY_REPORT.json", out)
        write_validity_md(out)
        log("VALIDITY pass=%s" % out["pass"])
        return 0 if out["pass"] else 3
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        log("FAIL %r\n%s" % (e, tb))
        err = {"pass": False, "error": str(e), "traceback": tb, "beta": None}
        dump(PARITY / "validity.json", err)
        dump(DOCS / "VALIDITY_REPORT.json", err)
        try:
            write_validity_md(err)
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
