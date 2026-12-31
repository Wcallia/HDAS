# -*- coding: utf-8 -*-
"""t157u snapshot gradient diagnosis on official P15 2k/8k checkpoints.

Frozen before measurement in docs/p15_eft_kl/GRADIENT_DIAGNOSIS_SPEC.md.
Copies only; no optimizer.step; does not write official checkpoints; does
not change beta. At most 5 valid minibatches per checkpoint, at most 8
checkpoints. Missing checkpoints are recorded, never retrained.

This is a checkpoint snapshot, not the original training gradient time
series, and must not be used to retune beta or start P16.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103")
DATA_ROOT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024")
P15 = DATA_ROOT / "p15_eft_kl_20261113"
PAIR = DATA_ROOT / "p15_p14_paired_20261116"
OUT = PAIR / "grad_diagnosis"
LOGDIR = PAIR / "logs" / "grad_diagnosis"

LAMBDA = 6.978305848598663
BETA = 0.020537156734731235
SLOTS = 200
MIN_VALID_PER_CKPT = 5
G_PPO_FLOOR = 1e-12
DEVICE = "cpu"

# Frozen pairing: (p15_seed, slots, generator_seed)
PAIRS = (
    (1, 2000, 25931),
    (2, 2000, 25932),
    (3, 2000, 25933),
    (4, 2000, 25934),
    (1, 8000, 25935),
    (2, 8000, 25936),
    (3, 8000, 25937),
    (4, 8000, 25938),
)
EXPECTED_ACTOR0 = {
    (1, 2000): "bc97865411f88f80090881a2f0c87d9d0d9e94e53504a0a1f4d5f0183035cab2",
    (1, 8000): "eade1b4d4b916257b16f8b2617c1753b9c80f7ca166c18ae5a282d4c762617fe",
    (2, 2000): "67e4acc7d6430cd21a421a1ea87e66127ab1b3defd6d06ecdd5a775e7ab29510",
    (2, 8000): "0a433592e314730435bbc41e3af8aaf31e10406dcfc4cbeffaa938f64df62e2f",
    (3, 2000): "19c378dc63a0fb1156fc82a36b9261c62752e54bd8a917491a1cbda7fe255b92",
    (3, 8000): "e1eeddb8c954e474ea17850c2e0935df76d2d838a4fb714c708e0654e4ca02de",
    (4, 2000): "8d1936202e369e10886f87905d87aec49ce683ebcd3cbbd1017229d6c905713f",
    (4, 8000): "39225306d1a76aeb133a6dd63629a58f59c177927b56d4ea7e943812ae589ec9",
}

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
from onpolicy.algorithms.utils.util import check
from onpolicy.utils.eft_kl import mean_kl_from_logits

ENV_FLAGS = expand(
    "settingC",
    "--c0_r1_protocol --c0_r1_arrival_horizon 200 --gamma 1.0 "
    "--c0_r1_save_every_slots 2000 --cloud_max_concurrency 2 --train_scenario_mix "
    "--eft_fixed_prior --eft_fixed_prior_scale 6.978305848598663 "
    "--eft_kl_beta 0.020537156734731235 "
    "--episode_length 200 --num_mini_batch 1 --ppo_epoch 15 --data_chunk_length 10",
)

FORBIDDEN_WRITE_MARKERS = (
    "settingC_20001",
    "settingC_21001",
    "settingC_22001",
    "settingC_23001",
    "evals_8k_20001",
    "evals_8k_21001",
    "evals_8k_22001",
    "evals_8k_23001",
    "runs_p14",
    "runs_p15",
)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = now() + " " + msg
    print(line, flush=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    with open(LOGDIR / "diagnosis.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")


def git_head():
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True)
    return (r.stdout or "").strip()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def refuse_forbidden(path):
    s = str(path).replace("\\", "/")
    for tok in FORBIDDEN_WRITE_MARKERS:
        if tok in s:
            raise RuntimeError("refusing to touch reserved/official path: %s" % s)


def flags(gen_seed):
    return config_flags("full", gen_seed, SLOTS) + ENV_FLAGS.split()


def actor_grad_l2(actor):
    tot = 0.0
    n_with = 0
    for p in actor.parameters():
        if p.grad is None:
            continue
        tot += float(p.grad.detach().pow(2).sum().item())
        n_with += 1
    return tot ** 0.5, n_with


def official_ckpt_dir(seed, slots):
    return P15 / "runs_p15" / ("seed%d" % seed) / "models" / ("checkpoint_slots_%d" % slots)


def copy_official(seed, slots, dest):
    src = official_ckpt_dir(seed, slots)
    if not src.is_dir():
        return None, 0, None, "missing_dir"
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in src.glob("*.pt"):
        shutil.copy2(p, dest / p.name)
        n += 1
    actor0 = dest / "actor_agent0.pt"
    if not actor0.is_file():
        return str(src), n, None, "missing_actor0"
    digest = sha256_file(actor0)
    expect = EXPECTED_ACTOR0[(seed, slots)]
    if digest != expect:
        return str(src), n, digest, "hash_mismatch expected %s" % expect
    return str(src), n, digest, None


def load_copied_weights(runner, model_dir):
    model_dir = Path(model_dir)
    loaded = []
    for i, trainer in enumerate(runner.trainer):
        ap = model_dir / ("actor_agent%d.pt" % i)
        cp = model_dir / ("critic_agent%d.pt" % i)
        if ap.is_file():
            trainer.policy.actor.load_state_dict(torch.load(ap, map_location="cpu"))
            loaded.append(ap.name)
        if cp.is_file():
            trainer.policy.critic.load_state_dict(torch.load(cp, map_location="cpu"))
            loaded.append(cp.name)
        # official vnrom_*.pt are empty; do not load
    if not loaded:
        raise RuntimeError("failed to load weights from %s" % model_dir)
    return loaded


def ppo_and_kl_terms(trainer, sample):
    critic_extra = {}
    if len(sample) > 0 and isinstance(sample[-1], dict):
        critic_extra = {k: v for k, v in sample[-1].items() if v is not None}
        sample_body = sample[:-1]
    else:
        sample_body = sample
    if len(sample_body) == 12:
        share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch = sample_body
    else:
        share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch, _ = sample_body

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
        if logits is None:
            raise RuntimeError("failed to capture masked policy logits")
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
        beta_kl = float(BETA) * kl
        mask_sum = float(actor_masks_batch.sum().detach().cpu().item())
        dag_split = minibatch_dag_split(critic_extra, actor_masks_batch)
        return {
            "ppo_policy_term": policy_action_loss,
            "kl": kl,
            "beta_kl": beta_kl,
            "mask_sum": mask_sum,
            "dag_split": dag_split,
            "extra_keys": sorted(critic_extra.keys()),
        }
    finally:
        actor.act._capture_masked_logits = prev_cap


def minibatch_dag_split(critic_extra, actor_masks_batch):
    """Count real vs background rows inside this minibatch if dag_node_mask aligns."""
    mask = critic_extra.get("dag_node_mask") if critic_extra else None
    if mask is None:
        return {"alignable": False, "reason": "dag_node_mask_absent_from_minibatch_extra",
                "real_mask_sum": None, "background_mask_sum": None, "rule": None}
    arr = mask.detach().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)
    am = actor_masks_batch.detach().cpu().numpy().reshape(-1)
    if arr.ndim >= 2:
        flat = arr.reshape(arr.shape[0], -1) if arr.shape[0] == am.shape[0] else arr.reshape(-1, arr.shape[-1])
    else:
        flat = arr.reshape(-1, 1)
    if flat.shape[0] != am.shape[0]:
        if flat.shape[0] > am.shape[0]:
            flat = flat[:am.shape[0]]
        else:
            return {"alignable": False,
                    "reason": "dag_node_mask_rows_%d_!=_mask_%d" % (flat.shape[0], am.shape[0]),
                    "real_mask_sum": None, "background_mask_sum": None, "rule": None}
    is_real = flat.sum(axis=1) > 0
    am_pos = am.reshape(-1) > 0
    real_sum = float((is_real & am_pos).sum())
    bg_sum = float((~is_real & am_pos).sum())
    return {
        "alignable": True,
        "reason": None,
        "real_mask_sum": real_sum,
        "background_mask_sum": bg_sum,
        "rule": "dag_node_mask_sum>0 => real_task, else background",
    }


def measure_batch(trainer, sample):
    actor = trainer.policy.actor
    terms = ppo_and_kl_terms(trainer, sample)
    rec = {
        "mask_sum": terms["mask_sum"],
        "L_PPO_policy": float(terms["ppo_policy_term"].detach().cpu().item()) if torch.isfinite(terms["ppo_policy_term"]).all() else float("nan"),
        "KL": float(terms["kl"].detach().cpu().item()) if torch.isfinite(terms["kl"]).all() else float("nan"),
        "beta": BETA,
        "dag_split": terms["dag_split"],
        "extra_keys": terms["extra_keys"],
    }
    trainer.policy.actor_optimizer.zero_grad()
    if hasattr(trainer.policy, "critic") and getattr(trainer.policy.critic, "zero_grad", None):
        trainer.policy.critic.zero_grad()
    terms["ppo_policy_term"].backward(retain_graph=True)
    g_ppo, n_ppo = actor_grad_l2(actor)
    rec["g_PPO"] = g_ppo
    rec["n_actor_params_g_PPO"] = n_ppo
    trainer.policy.actor_optimizer.zero_grad()
    if hasattr(trainer.policy, "critic") and getattr(trainer.policy.critic, "zero_grad", None):
        trainer.policy.critic.zero_grad()
    terms["beta_kl"].backward(retain_graph=True)
    g_beta, n_beta = actor_grad_l2(actor)
    rec["g_betaKL"] = g_beta
    rec["n_actor_params_g_betaKL"] = n_beta
    trainer.policy.actor_optimizer.zero_grad()
    if hasattr(trainer.policy, "critic") and getattr(trainer.policy.critic, "zero_grad", None):
        trainer.policy.critic.zero_grad()
    terms["kl"].backward()
    g_kl, n_kl = actor_grad_l2(actor)
    rec["g_KL_unscaled"] = g_kl
    rec["n_actor_params_g_KL"] = n_kl
    trainer.policy.actor_optimizer.zero_grad()
    rec["ratio_g_betaKL_over_g_PPO"] = (g_beta / g_ppo) if g_ppo > 0 else None
    rec["ratio_g_KL_over_g_PPO_note_not_a_new_beta"] = (g_kl / g_ppo) if g_ppo > 0 else None
    rec["L_PPO_finite"] = bool(math.isfinite(rec["L_PPO_policy"]))
    rec["KL_finite"] = bool(math.isfinite(rec["KL"]))
    rec["g_PPO_finite"] = bool(math.isfinite(g_ppo))
    rec["g_betaKL_finite"] = bool(math.isfinite(g_beta))
    rec["valid"] = bool(
        rec["mask_sum"] > 0
        and rec["L_PPO_finite"] and rec["KL_finite"]
        and rec["g_PPO_finite"] and rec["g_betaKL_finite"]
        and g_ppo > G_PPO_FLOOR
    )
    for t in terms.values():
        if torch.is_tensor(t):
            t.detach()
    return rec


def iterate_minibatches(runner):
    runner.compute()
    out = []
    for aid, trainer in enumerate(runner.trainer):
        buf = runner.buffer[aid]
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
        for bi, sample in enumerate(gen):
            out.append((aid, bi, trainer, sample))
    return out


def classify_real_vs_background(buf, n_rows):
    ctx_seq = buf.actor_context
    label = np.full((n_rows,), "background", dtype=object)
    rule = "no_dag_evidence_means_background"
    used = None
    if ctx_seq and "dag_node_mask" in ctx_seq:
        mask = np.asarray(ctx_seq["dag_node_mask"])
        if mask.ndim >= 2:
            flat = mask.reshape(-1, mask.shape[-1])
            if flat.shape[0] != n_rows:
                if flat.shape[0] > n_rows:
                    flat = flat[:n_rows]
                elif flat.shape[0] < n_rows:
                    raise RuntimeError("dag_node_mask rows %d != %d" % (flat.shape[0], n_rows))
            is_real = flat.sum(axis=1) > 0
            label = np.where(is_real, "real_task", "background")
            used = "dag_node_mask_sum>0"
            rule = "dag_node_mask_sum>0 => real_task, else background"
    elif ctx_seq:
        flags_ = []
        if "is_critical" in ctx_seq:
            flags_.append(np.asarray(ctx_seq["is_critical"]).reshape(-1)[:n_rows] > 0)
        if "is_compute_intensive" in ctx_seq:
            flags_.append(np.asarray(ctx_seq["is_compute_intensive"]).reshape(-1)[:n_rows] > 0)
        if "placement_cost_feat" in ctx_seq:
            feat = np.asarray(ctx_seq["placement_cost_feat"])
            rem = feat.reshape(-1, feat.shape[-2], feat.shape[-1])[:n_rows, 0, -1]
            flags_.append(rem > 0)
        if flags_:
            is_real = flags_[0]
            for f in flags_[1:]:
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


def per_row_kl(teacher, logits):
    # KL(teacher || policy) per row, unreduced; used only for buffer observation
    t = torch.softmax(teacher, dim=-1)
    log_p = torch.log_softmax(logits, dim=-1)
    return (t * (torch.log(t.clamp(min=1e-12)) - log_p)).sum(dim=-1)


def buffer_kind_observation(runner):
    rows = []
    for aid, trainer in enumerate(runner.trainer):
        buf = runner.buffer[aid]
        avail = None if buf.available_actions is None else buf.available_actions[:-1].reshape(
            -1, *buf.available_actions.shape[2:])
        ctx = buf.flat_actor_context() if hasattr(buf, "flat_actor_context") else {}
        ev = trainer.policy.actor.evaluate_actions(
            buf.obs[:-1].reshape(-1, *buf.obs.shape[2:]),
            buf.rnn_states[0:1].reshape(-1, *buf.rnn_states.shape[2:]),
            buf.actions.reshape(-1, *buf.actions.shape[2:]),
            buf.masks[:-1].reshape(-1, *buf.masks.shape[2:]),
            avail,
            buf.active_masks[:-1].reshape(-1, *buf.active_masks.shape[2:]),
            **ctx,
        )
        _ = ev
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
            }
        rows.append(rec)
    summary = {
        "real_task_n_active": int(sum(r["real_task"]["n_active"] for r in rows)),
        "background_n_active": int(sum(r["background"]["n_active"] for r in rows)),
        "classifier_used": sorted(set(r["classifier"] for r in rows)),
        "rule": rows[0]["rule"] if rows else None,
        "by_agent": rows,
    }
    def _pool(kind):
        nums, dens = [], []
        for r in rows:
            n = r[kind]["n_active"]
            m = r[kind]["mean_kl"]
            if n and m is not None:
                nums.append(m * n)
                dens.append(n)
        return (sum(nums) / sum(dens)) if dens else None
    summary["real_task_mean_kl_pooled"] = _pool("real_task")
    summary["background_mean_kl_pooled"] = _pool("background")
    return summary


def buffer_digest(runner, gen_seed):
    h = hashlib.sha256()
    h.update(str(gen_seed).encode())
    for aid, buf in enumerate(runner.buffer):
        for name in ("obs", "actions", "available_actions", "active_masks"):
            a = getattr(buf, name, None)
            if a is None:
                continue
            arr = np.asarray(a)
            h.update(name.encode())
            h.update(str(aid).encode())
            h.update(str(arr.shape).encode())
            h.update(arr.tobytes())
    return h.hexdigest()


def run_checkpoint(seed, slots, gen_seed):
    src = official_ckpt_dir(seed, slots)
    rec = {
        "p15_seed": seed,
        "slots": slots,
        "generator_seed": gen_seed,
        "official_src": str(src),
        "missing": False,
        "skip_reason": None,
    }
    if not src.is_dir() or not (src / "actor_agent0.pt").is_file():
        rec["missing"] = True
        rec["skip_reason"] = "checkpoint_absent"
        log("MISSING P15 seed=%d slots=%d at %s (no retrain)" % (seed, slots, src))
        return rec
    work = OUT / "tmp" / ("seed%d_slots%d_gen%d" % (seed, slots, gen_seed))
    refuse_forbidden(work)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    log("build P15 seed=%d slots=%d generator=%d n_slots=%d device=%s" % (
        seed, slots, gen_seed, SLOTS, DEVICE))
    args, runner = build(flags(gen_seed), run_dir=str(work), device=DEVICE)
    if not bool(args.eft_fixed_prior):
        raise RuntimeError("actor missing eft_fixed_prior")
    cdir = work / "copied_official"
    src_s, nfiles, digest, err = copy_official(seed, slots, cdir)
    rec["n_copied_pt"] = nfiles
    rec["actor0_sha256"] = digest
    if err:
        rec["missing"] = True
        rec["skip_reason"] = err
        log("COPY FAIL seed=%d slots=%d: %s" % (seed, slots, err))
        try:
            shutil.rmtree(work)
        except OSError:
            pass
        return rec
    loaded = load_copied_weights(runner, cdir)
    actor0 = runner.trainer[0].policy.actor
    if abs(float(actor0._eft_fixed_prior_scale) - LAMBDA) > 1e-12:
        raise RuntimeError("lambda is %r" % actor0._eft_fixed_prior_scale)
    rollout(runner)
    rec["buffer_sha256"] = buffer_digest(runner, gen_seed)
    rec["n_loaded"] = len(loaded)
    try:
        rec["buffer_kind_observation"] = buffer_kind_observation(runner)
    except Exception as exc:
        rec["buffer_kind_observation"] = {"error": "%s: %s" % (type(exc).__name__, exc)}
        log("buffer_kind_observation failed seed=%d slots=%d: %s" % (seed, slots, exc))
    candidates = []
    selected = []
    for aid, bi, trainer, sample in iterate_minibatches(runner):
        m = measure_batch(trainer, sample)
        m["p15_seed"] = seed
        m["slots"] = slots
        m["generator_seed"] = gen_seed
        m["agent"] = aid
        m["minibatch"] = bi
        candidates.append(m)
        if m["valid"] and len(selected) < MIN_VALID_PER_CKPT:
            selected.append(m)
        log("  seed%d/%dk agent=%d mb=%d valid=%s selected=%s mask=%.1f KL=%s gPPO=%s g_betaKL=%s ratio=%s" % (
            seed, slots // 1000, aid, bi, m["valid"], m["valid"] and len(selected) <= MIN_VALID_PER_CKPT,
            m["mask_sum"], m["KL"], m["g_PPO"], m["g_betaKL"], m["ratio_g_betaKL_over_g_PPO"],
        ))
        # still walk the full fixed order so the candidate ledger is complete
    try:
        shutil.rmtree(work)
    except OSError:
        pass
    rec["n_candidates"] = len(candidates)
    rec["n_valid_candidates"] = sum(1 for r in candidates if r["valid"])
    rec["n_selected"] = len(selected)
    rec["shortfall"] = max(0, MIN_VALID_PER_CKPT - len(selected))
    rec["candidates"] = candidates
    rec["selected"] = selected
    return rec


def summarize(ckpts):
    selected = []
    for c in ckpts:
        selected.extend(c.get("selected") or [])
    ratios = [r["ratio_g_betaKL_over_g_PPO"] for r in selected if r.get("ratio_g_betaKL_over_g_PPO") is not None]
    def _stat(xs):
        xs = [x for x in xs if x is not None and math.isfinite(x)]
        if not xs:
            return None
        xs = sorted(xs)
        mid = xs[len(xs) // 2] if len(xs) % 2 == 1 else 0.5 * (xs[len(xs) // 2 - 1] + xs[len(xs) // 2])
        return {"n": len(xs), "mean": sum(xs) / len(xs), "median": mid, "min": xs[0], "max": xs[-1]}
    return {
        "n_checkpoints_measured": sum(1 for c in ckpts if not c.get("missing")),
        "n_checkpoints_missing": sum(1 for c in ckpts if c.get("missing")),
        "n_selected_total": len(selected),
        "g_PPO": _stat([r["g_PPO"] for r in selected]),
        "g_betaKL": _stat([r["g_betaKL"] for r in selected]),
        "ratio_g_betaKL_over_g_PPO": _stat(ratios),
        "KL": _stat([r["KL"] for r in selected]),
        "mask_sum": _stat([r["mask_sum"] for r in selected]),
        "note": "Snapshot on current P15 weights and new generators; not the training-time gradient series. Not a new beta.",
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    refuse_forbidden(OUT)
    head = git_head()
    payload = {
        "git_commit": head,
        "started": now(),
        "zone": "Asia/Shanghai",
        "beta_frozen": BETA,
        "lambda": LAMBDA,
        "slots_per_rollout": SLOTS,
        "device": DEVICE,
        "min_valid_per_ckpt": MIN_VALID_PER_CKPT,
        "g_PPO_floor": G_PPO_FLOOR,
        "pairs": [{"p15_seed": a, "slots": b, "generator_seed": c} for a, b, c in PAIRS],
        "snapshot_only": True,
        "beta_may_be_changed": False,
        "checkpoints": [],
    }
    dump(OUT / "status.json", payload)
    log("START git=%s beta=%s" % (head, BETA))
    ckpts = []
    for seed, slots, gen in PAIRS:
        rec = run_checkpoint(seed, slots, gen)
        ckpts.append(rec)
        payload["checkpoints"] = ckpts
        payload["current"] = "seed%d_slots%d" % (seed, slots)
        dump(OUT / "status.json", payload)
    payload["finished"] = now()
    payload["current"] = None
    payload["summary"] = summarize(ckpts)
    payload["pass"] = payload["summary"]["n_checkpoints_missing"] == 0
    dump(OUT / "diagnosis_result.json", payload)
    dump(OUT / "status.json", payload)
    # compact selected table
    rows = []
    for c in ckpts:
        for r in (c.get("selected") or []):
            rows.append({
                "p15_seed": r["p15_seed"], "slots": r["slots"], "generator_seed": r["generator_seed"],
                "agent": r["agent"], "minibatch": r["minibatch"], "valid": r["valid"],
                "mask_sum": r["mask_sum"], "KL": r["KL"],
                "g_PPO": r["g_PPO"], "g_betaKL": r["g_betaKL"],
                "ratio_g_betaKL_over_g_PPO": r["ratio_g_betaKL_over_g_PPO"],
                "g_KL_unscaled": r["g_KL_unscaled"],
                "dag_split": r.get("dag_split"),
            })
    dump(OUT / "selected_minibatches.json", rows)
    log("DONE n_selected=%d missing=%d" % (
        payload["summary"]["n_selected_total"], payload["summary"]["n_checkpoints_missing"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
