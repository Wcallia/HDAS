# -*- coding: utf-8 -*-
"""P15 beta calibration, exactly as frozen in docs/p15_eft_kl/CALIBRATION_SPEC.md (371b917).

Uses official P14 8k checkpoints (copied, never written back) and training-generator
seeds 21901-21904. Measures actor-only unscaled ||grad KL|| and ||grad L_PPO_policy||
on valid PPO minibatches, r = median of ratios, beta = 0.1 / r.
Stops on zero-denominator / non-finite / out-of-range; no clamp, no fallback.
Never uses WSR. Never reads or writes 20001, 21001, 22001, or 23001 eval traces.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103")
DATA_ROOT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024")
P14 = DATA_ROOT / "p14_eft_kl_20261112"
P15 = DATA_ROOT / "p15_eft_kl_20261113"
OUT = P15 / "calibration"
LOGDIR = P15 / "logs" / "calibration"
DOCS = ROOT / "docs" / "p15_eft_kl"
LAMBDA = 6.978305848598663
SLOTS = 200
PAIRS = ((1, 21901), (2, 21902), (3, 21903), (4, 21904))
MIN_VALID_PER_CKPT = 5
MIN_VALID_TOTAL = 20
G_PPO_FLOOR = 1e-12
BETA_LO = 1e-4
BETA_HI = 1e2
EXPECTED_ACTOR0 = {
    1: "2164e510c9a99696c5c568a46ab5363840a8baadd31049af52a9edb737c902ca",
    2: "849017de0c6a3bac277c468740c1de4d7b03f0d23ac9fb0d56c0655c4e63c00a",
    3: "056b768dbc599b34c9da482a6c9d5ae0ec0327ff981e175aafdba6758e7b64b4",
    4: "173a410bf6266a10f54044f6703d9634aa6f33fd4c5161b9dca21cb09b1c42ac",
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
    "--eft_fixed_prior --eft_fixed_prior_scale 6.978305848598663 --eft_kl_beta 0.0 "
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
)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = now() + " " + msg
    print(line, flush=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    with open(LOGDIR / "calibrate.log", "a", encoding="utf-8") as f:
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
            raise RuntimeError("refusing to touch reserved/eval path: %s" % s)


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


def copy_official_8k(seed, dest):
    src = P14 / "runs_p14" / ("seed%d" % seed) / "models" / "checkpoint_slots_8000"
    if not src.is_dir():
        raise FileNotFoundError("missing official P14 8k checkpoint %s" % src)
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in src.glob("*.pt"):
        shutil.copy2(p, dest / p.name)
        n += 1
    actor0 = dest / "actor_agent0.pt"
    digest = sha256_file(actor0)
    expect = EXPECTED_ACTOR0[seed]
    if digest != expect:
        raise RuntimeError("P14 seed %d actor_agent0.pt sha256=%s expected %s" % (seed, digest, expect))
    return str(src), n, digest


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
        # official vnrom_*.pt are empty; do not load (CALIBRATION_SPEC)
    if not loaded:
        raise RuntimeError("failed to load weights from %s" % model_dir)
    return loaded


def ppo_and_kl_terms(trainer, sample):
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
        mask_sum = float(actor_masks_batch.sum().detach().cpu().item())
        return {
            "ppo_policy_term": policy_action_loss,
            "kl": kl,
            "mask_sum": mask_sum,
        }
    finally:
        actor.act._capture_masked_logits = prev_cap


def measure_batch(trainer, sample):
    actor = trainer.policy.actor
    terms = ppo_and_kl_terms(trainer, sample)
    rec = {
        "mask_sum": terms["mask_sum"],
        "L_PPO_policy": float(terms["ppo_policy_term"].detach().cpu().item()) if torch.isfinite(terms["ppo_policy_term"]).all() else float("nan"),
        "KL": float(terms["kl"].detach().cpu().item()) if torch.isfinite(terms["kl"]).all() else float("nan"),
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
    terms["kl"].backward()
    g_kl, n_kl = actor_grad_l2(actor)
    rec["g_KL"] = g_kl
    rec["n_actor_params_g_KL"] = n_kl
    trainer.policy.actor_optimizer.zero_grad()
    rec["ratio"] = (g_kl / g_ppo) if g_ppo > 0 else None
    rec["L_PPO_finite"] = bool(math.isfinite(rec["L_PPO_policy"]))
    rec["KL_finite"] = bool(math.isfinite(rec["KL"]))
    rec["g_PPO_finite"] = bool(math.isfinite(g_ppo))
    rec["g_KL_finite"] = bool(math.isfinite(g_kl))
    rec["valid"] = bool(
        rec["mask_sum"] > 0
        and rec["L_PPO_finite"] and rec["KL_finite"]
        and rec["g_PPO_finite"] and rec["g_KL_finite"]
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


def run_checkpoint(seed, gen_seed):
    work = OUT / "tmp" / ("seed%d_gen%d" % (seed, gen_seed))
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    refuse_forbidden(work)
    log("build P14-8k seed=%d generator=%d slots=%d device=cpu" % (seed, gen_seed, SLOTS))
    args, runner = build(flags(gen_seed), run_dir=str(work), device="cpu")
    if not bool(args.eft_fixed_prior):
        raise RuntimeError("actor missing eft_fixed_prior")
    cdir = work / "copied_official_8k"
    src, nfiles, digest = copy_official_8k(seed, cdir)
    loaded = load_copied_weights(runner, cdir)
    actor0 = runner.trainer[0].policy.actor
    if abs(float(actor0._eft_fixed_prior_scale) - LAMBDA) > 1e-12:
        raise RuntimeError("lambda is %r" % actor0._eft_fixed_prior_scale)
    rollout(runner)
    digest_buf = buffer_digest(runner, gen_seed)
    rows = []
    for aid, bi, trainer, sample in iterate_minibatches(runner):
        rec = measure_batch(trainer, sample)
        rec["p14_seed"] = seed
        rec["generator_seed"] = gen_seed
        rec["agent"] = aid
        rec["minibatch"] = bi
        rows.append(rec)
        log("  seed%d agent=%d mb=%d valid=%s mask=%.1f L_PPO=%s KL=%s gPPO=%s gKL=%s ratio=%s" % (
            seed, aid, bi, rec["valid"], rec["mask_sum"], rec["L_PPO_policy"], rec["KL"],
            rec["g_PPO"], rec["g_KL"], rec["ratio"],
        ))
    try:
        shutil.rmtree(work)
    except OSError:
        pass
    n_valid = sum(1 for r in rows if r["valid"])
    return {
        "p14_seed": seed,
        "generator_seed": gen_seed,
        "official_src": src,
        "n_copied_pt": nfiles,
        "actor0_sha256": digest,
        "n_loaded": len(loaded),
        "buffer_sha256": digest_buf,
        "n_batches": len(rows),
        "n_valid": n_valid,
        "rows": rows,
    }


def stop_record(reason, payload):
    payload["pass"] = False
    payload["stop_reason"] = reason
    payload["finished"] = now()
    dump(OUT / "calibration_failed.json", payload)
    (OUT / "CALIBRATION_FAILED.md").write_text(
        "# P15 beta calibration STOPPED\n\nReason: %s\n\nSee calibration_failed.json. "
        "No fallback, no clamp, no validity/8k/22001.\n" % reason,
        encoding="utf-8",
    )
    log("STOP %s" % reason)
    return 2


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    head = git_head()
    started = now()
    log("START P15 beta calibration git=%s" % head)
    for seed, _ in PAIRS:
        src = P14 / "runs_p14" / ("seed%d" % seed) / "models" / "checkpoint_slots_8000" / "actor_agent0.pt"
        if not src.is_file():
            raise RuntimeError("missing official file %s" % src)
        got = sha256_file(src)
        if got != EXPECTED_ACTOR0[seed]:
            raise RuntimeError("official seed %d actor0 sha changed: %s" % (seed, got))
    per = []
    for seed, gen_seed in PAIRS:
        per.append(run_checkpoint(seed, gen_seed))

    payload = {
        "prereg": "371b917",
        "spec": "docs/p15_eft_kl/CALIBRATION_SPEC.md",
        "git_commit": head,
        "started": started,
        "zone": "Asia/Shanghai",
        "slots_per_checkpoint": SLOTS,
        "pairs": [{"p14_seed": a, "generator_seed": b} for a, b in PAIRS],
        "min_valid_per_checkpoint": MIN_VALID_PER_CKPT,
        "min_valid_total": MIN_VALID_TOTAL,
        "g_PPO_floor": G_PPO_FLOOR,
        "allowed_beta": [BETA_LO, BETA_HI],
        "summary_statistic": "median of g_KL/g_PPO over valid minibatches pooled across 4 checkpoints",
        "beta_formula": "0.1 / r",
        "checkpoints": per,
    }

    for rec in per:
        if rec["n_valid"] < MIN_VALID_PER_CKPT:
            return stop_record(
                "checkpoint P14 seed %d has n_valid=%d < %d" % (rec["p14_seed"], rec["n_valid"], MIN_VALID_PER_CKPT),
                payload,
            )
    valid_ratios = []
    for rec in per:
        for row in rec["rows"]:
            if row["valid"]:
                valid_ratios.append(float(row["ratio"]))
    if len(valid_ratios) < MIN_VALID_TOTAL:
        return stop_record("total valid minibatches %d < %d" % (len(valid_ratios), MIN_VALID_TOTAL), payload)

    r = float(statistics.median(valid_ratios))
    payload["n_valid_total"] = len(valid_ratios)
    payload["r"] = r
    payload["valid_ratios"] = valid_ratios
    if (not math.isfinite(r)) or r <= 0:
        return stop_record("r is non-finite or <= 0: %r" % r, payload)
    beta = 0.1 / r
    payload["beta"] = beta
    payload["beta_raw"] = beta
    if (not math.isfinite(beta)) or beta < BETA_LO or beta > BETA_HI:
        return stop_record("beta=%r outside allowed [%s, %s] or non-finite" % (beta, BETA_LO, BETA_HI), payload)

    payload["pass"] = True
    payload["finished"] = now()
    dump(OUT / "calibration_result.json", payload)
    lines = [
        "# P15 beta calibration result",
        "",
        "- Time: %s to %s (Asia/Shanghai)" % (started, payload["finished"]),
        "- Code: `%s`" % head,
        "- Spec: CALIBRATION_SPEC.md / PREREG 371b917",
        "- Inputs: official P14 8k checkpoints seeds 1-4, copied only; generators 21901-21904; 200 slots; CPU",
        "- Valid minibatches: %d (per checkpoint: %s)" % (
            len(valid_ratios),
            ", ".join("seed%d=%d" % (c["p14_seed"], c["n_valid"]) for c in per),
        ),
        "- r = median(g_KL / g_PPO) = %.10g" % r,
        "- beta = 0.1 / r = %.10g" % beta,
        "- Allowed range: [%g, %g]; no clamp was applied" % (BETA_LO, BETA_HI),
        "- This beta is shared by P15 seeds 1-4 and will not be changed from WSR or later gradient ratios",
        "",
        "Per-batch rows and digests: calibration_result.json",
        "",
    ]
    md = "\n".join(lines)
    (OUT / "CALIBRATION_RESULT.md").write_text(md, encoding="utf-8")
    shutil.copy2(OUT / "CALIBRATION_RESULT.md", DOCS / "CALIBRATION_RESULT.md")
    shutil.copy2(OUT / "calibration_result.json", DOCS / "calibration_result.json")
    log("CALIBRATION OK beta=%s r=%s n_valid=%d" % (beta, r, len(valid_ratios)))
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
