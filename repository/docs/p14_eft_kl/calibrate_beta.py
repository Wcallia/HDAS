# -*- coding: utf-8 -*-
"""P14 beta calibration on training-generator seeds 19901-19904.

Exactly follows docs/p14_eft_kl/PREREG.md section 3:
  - freshly initialized P14 actor (P13 zero-init, lambda frozen, no updates)
  - 200 env slots per seed, including resource-occupying placements
  - S_PPO = mean of |PPO surrogate policy loss| at initialization
  - S_KL  = mean D_KL(pi_EFT || U_legal)
  - beta  = S_PPO / S_KL, clamped to [1e-3, 1e3]
  - failure if S_PPO or S_KL is non-finite, or S_KL <= 1e-12

Never reads or writes 20001-20020 or 21001-21020. Does not use WSR.
Runs on CPU so it does not contend with Flat-MAPPO on the GPU.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103")
DATA = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p14_eft_kl_20261112")
OUT = DATA / "calibration"
LOGDIR = DATA / "logs" / "calibration"
SEEDS = (19901, 19902, 19903, 19904)
SLOTS = 200
LAMBDA = 6.978305848598663
BETA_LO = 1e-3
BETA_HI = 1e3
KL_FLOOR = 1e-12

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
os.environ["PYTHONPATH"] = str(ROOT)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["P1_SKIP_ROLLOUT_DUMP"] = "1"

from presets import expand
from revision_experiment import config_flags
from check_critic_consistency import build, rollout
from onpolicy.algorithms.utils.util import check
from onpolicy.utils.eft_kl import mean_kl_from_logits, mean_kl_teacher_uniform, teacher_illegal_mass, policy_illegal_mass

ENV_FLAGS = expand(
    "settingC",
    "--c0_r1_protocol --c0_r1_arrival_horizon 200 --gamma 1.0 "
    "--c0_r1_save_every_slots 2000 --cloud_max_concurrency 2 --train_scenario_mix "
    "--eft_fixed_prior --eft_fixed_prior_scale 6.978305848598663 --eft_kl_beta 0.0",
)


def log(m):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + m
    print(line, flush=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    with open(LOGDIR / "calibrate_beta.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def flags_for(seed):
    return config_flags("full", seed, SLOTS) + ENV_FLAGS.split()


def capture_teacher_and_policy(trainer, sample):
    """Forward evaluate_actions with logit capture; return teacher, policy, mask."""
    critic_extra = {}
    if len(sample) > 0 and isinstance(sample[-1], dict):
        critic_extra = {k: v for k, v in sample[-1].items() if v is not None}
        sample = sample[:-1]
    if len(sample) == 12:
        share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch = sample
    else:
        share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch, _ = sample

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
    prev_beta = float(getattr(actor, "_eft_kl_beta", 0.0) or 0.0)
    prev_cap = bool(getattr(actor.act, "_capture_masked_logits", False))
    actor._eft_kl_beta = 1.0
    actor.act._capture_masked_logits = True
    try:
        values, action_log_probs, dist_entropy = trainer.policy.evaluate_actions(
            share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch,
            actions_batch, masks_batch, available_actions_batch, active_masks_batch,
            **critic_extra,
        )
        logits = actor._last_masked_logits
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
        return {
            "abs_policy_loss": float(policy_action_loss.detach().abs().cpu().item()),
            "policy_loss": float(policy_action_loss.detach().cpu().item()),
            "teacher": teacher.detach(),
            "logits": logits.detach(),
            "actor_masks": actor_masks_batch.detach(),
            "available_actions": available_actions_batch,
            "kl_teacher_uniform": float(mean_kl_teacher_uniform(teacher, available_actions_batch, actor_masks_batch).detach().cpu().item()),
            "kl_teacher_policy": float(mean_kl_from_logits(teacher, logits, actor_masks_batch).detach().cpu().item()),
            "teacher_illegal_max": float(teacher_illegal_mass(teacher, available_actions_batch).max().item()) if available_actions_batch is not None else 0.0,
            "policy_illegal_max": float(policy_illegal_mass(logits, available_actions_batch).max().item()) if available_actions_batch is not None else 0.0,
        }
    finally:
        actor._eft_kl_beta = prev_beta
        actor.act._capture_masked_logits = prev_cap
        actor._last_masked_logits = None
        actor.act._last_masked_logits = None
        del values, dist_entropy


def buffer_digest(runner, seed):
    h = hashlib.sha256()
    meta = {"seed": seed, "agents": []}
    for aid, buf in enumerate(runner.buffer):
        pieces = []
        for name in ("obs", "actions", "available_actions", "active_masks", "action_log_probs"):
            arr = getattr(buf, name, None)
            if arr is None:
                continue
            a = np.ascontiguousarray(arr)
            pieces.append((name, a.shape, str(a.dtype), sha256_bytes(a.tobytes())))
            h.update(name.encode())
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
        ctx = {}
        if hasattr(buf, "flat_actor_context"):
            try:
                ctx = buf.flat_actor_context()
            except Exception as e:
                ctx = {"error": str(e)}
        eft_sha = None
        if isinstance(ctx, dict) and ctx.get("eft") is not None:
            eft = np.ascontiguousarray(ctx["eft"])
            eft_sha = sha256_bytes(eft.tobytes())
            h.update(b"eft")
            h.update(eft.tobytes())
            pieces.append(("eft", eft.shape, str(eft.dtype), eft_sha))
        meta["agents"].append({"agent": aid, "arrays": pieces, "eft_sha256": eft_sha})
    return h.hexdigest(), meta


def collect_seed(seed):
    work = OUT / "tmp" / ("seed%d" % seed)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    log("rollout seed %d slots=%d device=cpu" % (seed, SLOTS))
    args, runner = build(flags_for(seed), run_dir=str(work), device="cpu")
    if not bool(args.eft_fixed_prior):
        raise RuntimeError("calibration actor missing eft_fixed_prior")
    actor0 = runner.trainer[0].policy.actor
    if abs(float(actor0._eft_fixed_prior_scale) - LAMBDA) > 1e-12:
        raise RuntimeError("lambda is %r, expected %r" % (actor0._eft_fixed_prior_scale, LAMBDA))
    rollout(runner)
    # Advantages as in R_MAPPO.train, no parameter update.
    recs = []
    runner.compute()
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
        buf._yield_critic_extra = True
        if trainer._use_recurrent_policy:
            gen = buf.recurrent_generator(advantages, trainer.num_mini_batch, trainer.data_chunk_length)
        elif trainer._use_naive_recurrent:
            gen = buf.naive_recurrent_generator(advantages, trainer.num_mini_batch)
        else:
            gen = buf.feed_forward_generator(advantages, trainer.num_mini_batch)
        # One epoch, all minibatches, no optimizer step (PREREG: at initialization).
        for sample in gen:
            rec = capture_teacher_and_policy(trainer, sample)
            rec["agent"] = aid
            recs.append(rec)
    digest, meta = buffer_digest(runner, seed)
    try:
        runner.envs.close()
        runner.writter.close()
    except Exception:
        pass
    n_legal = [r["kl_teacher_uniform"] for r in recs]
    abs_losses = [r["abs_policy_loss"] for r in recs]
    out = {
        "seed": seed,
        "n_minibatches": len(recs),
        "S_PPO_mean_abs": float(np.mean(abs_losses)) if abs_losses else float("nan"),
        "S_KL_mean": float(np.mean(n_legal)) if n_legal else float("nan"),
        "kl_teacher_policy_mean": float(np.mean([r["kl_teacher_policy"] for r in recs])) if recs else float("nan"),
        "teacher_illegal_max": float(max(r["teacher_illegal_max"] for r in recs)) if recs else float("nan"),
        "policy_illegal_max": float(max(r["policy_illegal_max"] for r in recs)) if recs else float("nan"),
        "abs_policy_loss_per_minibatch": abs_losses,
        "kl_teacher_uniform_per_minibatch": n_legal,
        "kl_teacher_policy_per_minibatch": [r["kl_teacher_policy"] for r in recs],
        "digest_sha256": digest,
        "buffer_meta": meta,
    }
    log("seed %d S_PPO=%s S_KL=%s KL(pi_EFT||pi_theta)=%s digest=%s" % (
        seed, out["S_PPO_mean_abs"], out["S_KL_mean"], out["kl_teacher_policy_mean"], digest))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    git = os.popen('git -C "%s" rev-parse HEAD' % ROOT).read().strip()
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    log("P14 beta calibration start git=%s seeds=%s" % (git, list(SEEDS)))
    per_seed = []
    try:
        for seed in SEEDS:
            per_seed.append(collect_seed(seed))
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        log("FAIL %r\n%s" % (e, tb))
        dump(OUT / "calibration_failed.json", {"pass": False, "error": str(e), "traceback": tb, "per_seed": per_seed})
        return 1

    s_ppo_vals = [s["S_PPO_mean_abs"] for s in per_seed]
    s_kl_vals = [s["S_KL_mean"] for s in per_seed]
    # Global means: average of the per-seed minibatch-means (equal seed weight).
    s_ppo = float(np.mean(s_ppo_vals))
    s_kl = float(np.mean(s_kl_vals))
    finite = math.isfinite(s_ppo) and math.isfinite(s_kl)
    if (not finite) or s_kl <= KL_FLOOR:
        rec = {
            "pass": False,
            "reason": "non-finite or S_KL <= 1e-12",
            "S_PPO": s_ppo,
            "S_KL": s_kl,
            "per_seed": per_seed,
            "git_commit": git,
        }
        dump(OUT / "calibration_result.json", rec)
        log("CALIBRATION FAILED S_PPO=%r S_KL=%r" % (s_ppo, s_kl))
        return 2
    beta_raw = s_ppo / s_kl
    clamped = False
    beta = beta_raw
    if beta_raw < BETA_LO:
        beta = BETA_LO
        clamped = True
    elif beta_raw > BETA_HI:
        beta = BETA_HI
        clamped = True
    rec = {
        "pass": True,
        "method": "S_PPO / S_KL with S_PPO=mean|surrogate policy loss| at init, S_KL=mean KL(pi_EFT || U_legal)",
        "prereg": "f9c9404",
        "git_commit": git,
        "seeds": list(SEEDS),
        "slots_per_seed": SLOTS,
        "device": "cpu",
        "lambda": LAMBDA,
        "S_PPO": s_ppo,
        "S_KL": s_kl,
        "S_PPO_per_seed": s_ppo_vals,
        "S_KL_per_seed": s_kl_vals,
        "beta_raw": beta_raw,
        "beta": beta,
        "clamped": clamped,
        "clamp_interval": [BETA_LO, BETA_HI],
        "started": started,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "zone": "Asia/Shanghai",
        "per_seed": per_seed,
        "note": "beta frozen here; not to be changed from development or blind WSR",
    }
    dump(OUT / "calibration_result.json", rec)
    md = OUT / "CALIBRATION_RESULT.md"
    md.write_text(
        "# P14 beta calibration result\n\n"
        "- Time: %s (Asia/Shanghai)\n"
        "- Code: `%s`\n"
        "- Seeds: %s, 200 env slots each, training generator, CPU\n"
        "- S_PPO (mean |surrogate policy loss| at init) = %.10g\n"
        "- S_KL (mean D_KL(pi_EFT || U_legal)) = %.10g\n"
        "- beta_raw = S_PPO / S_KL = %.10g\n"
        "- beta (frozen%s) = %.10g\n"
        "- Per-seed S_PPO: %s\n"
        "- Per-seed S_KL: %s\n"
        "- Transition digests: see calibration_result.json\n" % (
            rec["finished"], git, list(SEEDS), s_ppo, s_kl, beta_raw,
            ", clamped" if clamped else "", beta,
            s_ppo_vals, s_kl_vals,
        ),
        encoding="utf-8",
    )
    # Also copy a frozen copy into the docs tree for the commit (no WSR).
    docs = ROOT / "docs" / "p14_eft_kl"
    (docs / "CALIBRATION_RESULT.md").write_text(md.read_text(encoding="utf-8"), encoding="utf-8")
    shutil.copy2(OUT / "calibration_result.json", docs / "calibration_result.json")
    log("CALIBRATION OK beta=%s raw=%s clamped=%s" % (beta, beta_raw, clamped))
    return 0


if __name__ == "__main__":
    sys.exit(main())
