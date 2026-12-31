# -*- coding: utf-8 -*-
"""Diagnostic of frozen beta=0.001 on training-generator data.

Does not alter official checkpoints, beta, gates, or 20001/21001 traces.
Copies official P14 weights into a diagnostic workspace, or uses a fresh
init, then records PPO-policy-term vs KL-term gradient norms, KL values,
and parameter-update magnitudes on throwaway copies only.

Near-zero initial PPO surrogate (S_PPO ~ 1e-8) is why the prereg formula
clamped to 1e-3; this script does not conclude from loss values alone that
KL gradients are inactive.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103")
DATA = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p14_eft_kl_20261112")
OFFICIAL_RUNS = DATA / "runs_p14"
OUT = DATA / "diagnostics_beta"
LOGDIR = DATA / "logs" / "diagnostics_beta"
DOCS = ROOT / "docs" / "p14_eft_kl"
LAMBDA = 6.978305848598663
BETA = 0.001
# Training-generator diagnostic seeds; not a WSR replay, never 20001 or 21001.
DIAG_SEED = 19911
SLOTS = 200
SNAPSHOTS = (
    ("init_zero", None, 0),
    ("seed1_slots_2000", 1, 2000),
    ("seed1_slots_4000", 1, 4000),
    ("seed1_slots_6000", 1, 6000),
    ("seed1_slots_8000", 1, 8000),
)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
os.environ["PYTHONPATH"] = str(ROOT)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["P1_SKIP_ROLLOUT_DUMP"] = "1"
for k in list(os.environ):
    if k == "CUDA_VISIBLE_DEVICES" and str(os.environ.get(k, "")).strip() == "":
        os.environ.pop(k)

from presets import expand
from revision_experiment import config_flags
from check_critic_consistency import build, rollout
from onpolicy.algorithms.utils.util import check
from onpolicy.utils.eft_kl import mean_kl_from_logits

ENV_FLAGS = expand(
    "settingC",
    "--c0_r1_protocol --c0_r1_arrival_horizon 200 --gamma 1.0 "
    "--c0_r1_save_every_slots 2000 --cloud_max_concurrency 2 --train_scenario_mix "
    "--eft_fixed_prior --eft_fixed_prior_scale 6.978305848598663 --eft_kl_beta 0.001",
)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = now() + " " + msg
    print(line, flush=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    with open(LOGDIR / "diagnose.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")


def flags():
    return config_flags("full", DIAG_SEED, SLOTS) + ENV_FLAGS.split()


def actor_grad_l2(actor):
    tot = 0.0
    n_with = 0
    n_none = 0
    for p in actor.parameters():
        if p.grad is None:
            n_none += 1
            continue
        tot += float(p.grad.detach().pow(2).sum().item())
        n_with += 1
    return {"l2": tot ** 0.5, "n_params_with_grad": n_with, "n_params_without_grad": n_none}


def param_l2(actor):
    tot = 0.0
    for p in actor.parameters():
        tot += float(p.detach().pow(2).sum().item())
    return tot ** 0.5


def last_layer_l2(actor):
    tot = 0.0
    n = 0
    for name, p in actor.named_parameters():
        if "act.action_out" in name or name.endswith("action_out.weight") or name.endswith("action_out.bias"):
            tot += float(p.detach().pow(2).sum().item())
            n += 1
    return {"l2": tot ** 0.5, "n_tensors": n}


def vec_delta(a, b):
    tot = 0.0
    for pa, pb in zip(a.parameters(), b.parameters()):
        tot += float((pa.detach() - pb.detach()).pow(2).sum().item())
    return tot ** 0.5


def copy_official_snapshot(seed, slots, dest):
    src = OFFICIAL_RUNS / ("seed%d" % seed) / "models" / ("checkpoint_slots_%d" % slots)
    if not src.is_dir():
        # some layouts store final weights at models/ for 8000
        alt = OFFICIAL_RUNS / ("seed%d" % seed) / "models"
        if slots == 8000 and alt.is_dir():
            src = alt
        else:
            raise FileNotFoundError("missing official checkpoint %s" % src)
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    # copy only top-level *.pt, not nested later checkpoints
    for p in src.glob("*.pt"):
        shutil.copy2(p, dest / p.name)
        n += 1
    if n < 1:
        raise RuntimeError("no pt files copied from %s" % src)
    return str(src), n


def load_copied_weights(runner, model_dir):
    model_dir = Path(model_dir)
    loaded = []
    for i, trainer in enumerate(runner.trainer):
        ap = model_dir / ("actor_agent%d.pt" % i)
        cp = model_dir / ("critic_agent%d.pt" % i)
        vp = model_dir / ("vnrom_agent%d.pt" % i)
        if ap.is_file():
            sd = torch.load(ap, map_location="cpu")
            trainer.policy.actor.load_state_dict(sd)
            loaded.append(ap.name)
        if cp.is_file():
            sd = torch.load(cp, map_location="cpu")
            trainer.policy.critic.load_state_dict(sd)
            loaded.append(cp.name)
        if vp.is_file() and getattr(trainer, "value_normalizer", None) is not None:
            sd = torch.load(vp, map_location="cpu")
            # Official P14 vnrom_*.pt files are empty OrderedDicts; skip rather
            # than fail. Actor/critic weights are what this diagnostic needs.
            if isinstance(sd, dict) and sd and hasattr(trainer.value_normalizer, "state_dict"):
                expect = set(trainer.value_normalizer.state_dict().keys())
                if expect.issubset(set(sd.keys())):
                    trainer.value_normalizer.load_state_dict(sd)
                    loaded.append(vp.name)
    if not loaded:
        raise RuntimeError("failed to load any weights from %s" % model_dir)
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
    prev_beta = float(getattr(actor, "_eft_kl_beta", 0.0) or 0.0)
    prev_cap = bool(getattr(actor.act, "_capture_masked_logits", False))
    actor._eft_kl_beta = BETA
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
        if trainer._p1_actor_decision_mask:
            frac = (actor_masks_batch.sum() / active_masks_batch.sum().clamp(min=1.0)).detach()
            entropy_term = dist_entropy * frac
        else:
            entropy_term = dist_entropy
        ppo_policy_term = policy_action_loss
        ppo_with_entropy = policy_action_loss - entropy_term * trainer.entropy_coef
        kl = mean_kl_from_logits(teacher, logits, actor_masks_batch)
        kl_term = kl.to(dtype=policy_action_loss.dtype) * BETA
        return {
            "ppo_policy_term": ppo_policy_term,
            "ppo_with_entropy": ppo_with_entropy,
            "kl": kl,
            "kl_term": kl_term,
            "dist_entropy": float(dist_entropy.detach().cpu().item()) if torch.is_tensor(dist_entropy) else float(dist_entropy),
        }
    finally:
        actor._eft_kl_beta = prev_beta
        actor.act._capture_masked_logits = prev_cap


def measure_split_grads(trainer, sample, take_step=False):
    actor = trainer.policy.actor
    before = [p.detach().clone() for p in actor.parameters()]
    before_norm = param_l2(actor)
    terms = ppo_and_kl_terms(trainer, sample)
    rec = {
        "L_PPO_surrogate": float(terms["ppo_policy_term"].detach().cpu().item()),
        "L_PPO_with_entropy": float(terms["ppo_with_entropy"].detach().cpu().item()),
        "KL": float(terms["kl"].detach().cpu().item()),
        "beta_times_KL": float(terms["kl_term"].detach().cpu().item()),
        "beta": BETA,
        "dist_entropy": terms["dist_entropy"],
        "took_step": False,
        "param_l2_before": before_norm,
    }

    trainer.policy.actor_optimizer.zero_grad()
    terms["ppo_policy_term"].backward(retain_graph=True)
    rec["grad_l2_PPO_policy"] = actor_grad_l2(actor)

    trainer.policy.actor_optimizer.zero_grad()
    terms["kl_term"].backward(retain_graph=True)
    rec["grad_l2_beta_KL"] = actor_grad_l2(actor)

    trainer.policy.actor_optimizer.zero_grad()
    terms["kl"].backward(retain_graph=True)
    rec["grad_l2_KL_unscaled"] = actor_grad_l2(actor)

    g_ppo = rec["grad_l2_PPO_policy"]["l2"]
    g_kl = rec["grad_l2_beta_KL"]["l2"]
    rec["ratio_grad_betaKL_over_PPO"] = (g_kl / g_ppo) if g_ppo > 0 else None
    rec["ratio_defined"] = g_ppo > 0

    trainer.policy.actor_optimizer.zero_grad()
    combined = terms["ppo_with_entropy"] + terms["kl_term"]
    rec["L_actor_combined"] = float(combined.detach().cpu().item())
    if take_step:
        combined.backward()
        if trainer._use_max_grad_norm:
            rec["combined_grad_l2_before_clip"] = actor_grad_l2(actor)
            torch.nn.utils.clip_grad_norm_(actor.parameters(), trainer.max_grad_norm)
            rec["combined_grad_l2_after_clip"] = actor_grad_l2(actor)
        else:
            rec["combined_grad_l2_before_clip"] = actor_grad_l2(actor)
        trainer.policy.actor_optimizer.step()
        rec["took_step"] = True
        rec["param_l2_after"] = param_l2(actor)
        rec["param_l2_delta"] = (sum(float((p.detach() - b).pow(2).sum().item()) for p, b in zip(actor.parameters(), before))) ** 0.5
        rec["last_layer_after"] = last_layer_l2(actor)
    else:
        combined.backward()
        rec["combined_grad_l2"] = actor_grad_l2(actor)
        trainer.policy.actor_optimizer.zero_grad()
        rec["param_l2_delta"] = 0.0
    # drop graph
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


def run_snapshot(tag, official_seed, official_slots, take_one_step=False):
    work = OUT / "tmp" / tag
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    log("build snapshot=%s seed=%s slots=%s device=cpu" % (tag, official_seed, official_slots))
    args, runner = build(flags(), run_dir=str(work), device="cpu")
    if not bool(args.eft_fixed_prior):
        raise RuntimeError("diagnostic actor missing eft_fixed_prior")
    loaded = []
    src = None
    if official_seed is not None:
        cdir = work / "copied_official_weights"
        src, n = copy_official_snapshot(official_seed, official_slots, cdir)
        loaded = load_copied_weights(runner, cdir)
        log("loaded %d files from official copy of %s" % (len(loaded), src))
    actor0 = runner.trainer[0].policy.actor
    if abs(float(actor0._eft_fixed_prior_scale) - LAMBDA) > 1e-12:
        raise RuntimeError("lambda is %r" % actor0._eft_fixed_prior_scale)
    # ensure beta on trainers
    for tr in runner.trainer:
        tr._eft_kl_beta = BETA
        tr.policy.actor._eft_kl_beta = BETA
    rollout(runner)
    recs = []
    batches = iterate_minibatches(runner)
    # Measure grads on the first minibatch of trainer 0 without stepping, then
    # optionally one throwaway step on that same copy. Also average first-pass
    # no-step stats across agents for the first minibatch of each trainer.
    first_by_agent = {}
    for aid, bi, trainer, sample in batches:
        if bi != 0:
            continue
        rec = measure_split_grads(trainer, sample, take_step=False)
        rec["agent"] = aid
        rec["minibatch"] = bi
        first_by_agent[aid] = rec
        recs.append(rec)
        log("  %s agent=%d L_PPO=%.6g KL=%.6g bKL=%.6g gPPO=%.6g g_bKL=%.6g ratio=%s" % (
            tag, aid, rec["L_PPO_surrogate"], rec["KL"], rec["beta_times_KL"],
            rec["grad_l2_PPO_policy"]["l2"], rec["grad_l2_beta_KL"]["l2"], rec["ratio_grad_betaKL_over_PPO"],
        ))
    step_rec = None
    if take_one_step and batches:
        aid, bi, trainer, sample = batches[0]
        # re-measure with a step on agent 0 / mb 0 of this throwaway runner
        step_rec = measure_split_grads(trainer, sample, take_step=True)
        step_rec["agent"] = aid
        step_rec["minibatch"] = bi
        log("  %s STEP param_l2_delta=%.6g" % (tag, step_rec.get("param_l2_delta")))
    # cleanup runner work but keep copied weights? tmp can go; results are in JSON
    summary = {
        "tag": tag,
        "official_seed": official_seed,
        "official_slots": official_slots,
        "official_src": src,
        "n_loaded": len(loaded),
        "diag_rollout_seed": DIAG_SEED,
        "diag_slots": SLOTS,
        "device": "cpu",
        "beta": BETA,
        "n_agent_first_minibatches": len(first_by_agent),
        "mean_L_PPO_surrogate": float(np.mean([r["L_PPO_surrogate"] for r in first_by_agent.values()])) if first_by_agent else None,
        "mean_KL": float(np.mean([r["KL"] for r in first_by_agent.values()])) if first_by_agent else None,
        "mean_beta_times_KL": float(np.mean([r["beta_times_KL"] for r in first_by_agent.values()])) if first_by_agent else None,
        "mean_grad_l2_PPO_policy": float(np.mean([r["grad_l2_PPO_policy"]["l2"] for r in first_by_agent.values()])) if first_by_agent else None,
        "mean_grad_l2_beta_KL": float(np.mean([r["grad_l2_beta_KL"]["l2"] for r in first_by_agent.values()])) if first_by_agent else None,
        "mean_grad_l2_KL_unscaled": float(np.mean([r["grad_l2_KL_unscaled"]["l2"] for r in first_by_agent.values()])) if first_by_agent else None,
        "mean_ratio_grad_betaKL_over_PPO": float(np.mean([
            r["ratio_grad_betaKL_over_PPO"] for r in first_by_agent.values() if r["ratio_grad_betaKL_over_PPO"] is not None
        ])) if any(r["ratio_grad_betaKL_over_PPO"] is not None for r in first_by_agent.values()) else None,
        "step_on_copy": step_rec,
        "per_agent_first_minibatch": recs,
    }
    # drop large tmp after snapshot (official copies already read)
    try:
        shutil.rmtree(work)
    except OSError:
        pass
    return summary


def short_init_updates(n_updates=3):
    """From a fresh init, take a few throwaway PPO-style updates and record split grads."""
    work = OUT / "tmp" / "init_short_updates"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    log("short init updates n=%d seed=%d" % (n_updates, DIAG_SEED))
    args, runner = build(flags(), run_dir=str(work), device="cpu")
    for tr in runner.trainer:
        tr._eft_kl_beta = BETA
        tr.policy.actor._eft_kl_beta = BETA
    history = []
    for u in range(n_updates + 1):
        # measure at current weights (u=0 is exact init before any step)
        # collect a fresh 200-slot buffer each time on this throwaway runner
        if u == 0:
            rollout(runner)
        else:
            # next collection after the previous throwaway steps
            for b in runner.buffer:
                if hasattr(b, "after_update"):
                    b.after_update()
            rollout(runner)
        batches = iterate_minibatches(runner)
        # first minibatch, agent 0, no step then step through all first-pass minibatches of agent 0 only? 
        # Record agent-0 mb-0, then take official-style combined steps on ALL minibatches of ALL agents
        # so the next update is a real (throwaway) PPO epoch.
        first = None
        if batches:
            aid, bi, trainer, sample = batches[0]
            first = measure_split_grads(trainer, sample, take_step=False)
            first["agent"] = aid
            first["minibatch"] = bi
            first["update_index"] = u
            log("  update %d L_PPO=%.6g KL=%.6g gPPO=%.6g g_bKL=%.6g ratio=%s" % (
                u, first["L_PPO_surrogate"], first["KL"],
                first["grad_l2_PPO_policy"]["l2"], first["grad_l2_beta_KL"]["l2"],
                first["ratio_grad_betaKL_over_PPO"],
            ))
        if u < n_updates:
            # one throwaway epoch: step every minibatch with combined loss
            deltas = []
            for aid, bi, trainer, sample in batches:
                rec = measure_split_grads(trainer, sample, take_step=True)
                deltas.append(rec.get("param_l2_delta") or 0.0)
            if first is not None:
                first["mean_param_l2_delta_this_epoch"] = float(np.mean(deltas)) if deltas else 0.0
                first["n_steps_this_epoch"] = len(deltas)
        history.append(first)
    try:
        shutil.rmtree(work)
    except OSError:
        pass
    return history


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    log("START beta diagnostic beta=%s seed=%s (training generator; not 20001/21001)" % (BETA, DIAG_SEED))
    # confirm official dirs will only be read
    for s in (1, 2, 3, 4):
        if not (OFFICIAL_RUNS / ("seed%d" % s) / "complete.json").is_file():
            raise RuntimeError("missing official complete.json for seed %d" % s)
    snapshots = []
    # init without stepping official anything; allow one throwaway step record
    snapshots.append(run_snapshot("init_zero", None, 0, take_one_step=True))
    for tag, seed, slots in SNAPSHOTS[1:]:
        snapshots.append(run_snapshot(tag, seed, slots, take_one_step=True))
    updates = short_init_updates(n_updates=3)
    report = {
        "purpose": "diagnostic only; does not change gates, beta, or official checkpoints",
        "beta_frozen": BETA,
        "calibration_context": {
            "S_PPO": 1.9237398862781417e-08,
            "S_KL_teacher_uniform": 0.8390997030064447,
            "beta_raw": 2.2926237244340516e-08,
            "clamped_to": 0.001,
            "note": (
                "S_PPO is the mean |clipped PPO surrogate| at exact zero-init. After advantage "
                "standardization the minibatch mean advantage is near 0, and at zero-init "
                "pi_theta equals the EFT teacher so importance weights are 1 and KL(pi_EFT || pi_theta)=0. "
                "The prereg formula therefore hit the 1e-3 floor. A near-zero *loss value* at init "
                "does not by itself imply that KL gradients stay inactive after the policy leaves that point."
            ),
        },
        "rollout": {"generator": "training-generator", "seed": DIAG_SEED, "slots": SLOTS, "device": "cpu"},
        "snapshots": snapshots,
        "short_init_updates": updates,
        "started": now(),
        "zone": "Asia/Shanghai",
    }
    dump(OUT / "BETA_DIAGNOSTIC.json", report)
    # markdown
    lines = [
        "# P14 β=0.001 training-data diagnostic (not a gate input)",
        "",
        "- Frozen β = 0.001 from calibration 5787e4e / prereg f9c9404. Not recalibrated here.",
        "- Training-generator seed %d, %d slots, CPU. Official checkpoints were only copied; updates ran on throwaway copies." % (DIAG_SEED, SLOTS),
        "- 20001-20020 and 21001-21020 were not used.",
        "",
        "## Why calibration hit the 1e-3 floor",
        "",
        "S_PPO = 1.9237398862781417e-08, S_KL = D_KL(π_EFT ∥ U_legal) = 0.8390997030064447, "
        "β_raw = 2.2926237244340516e-08, clamped to 0.001. The tiny S_PPO is a property of the "
        "*initialized* PPO surrogate (standardized advantages plus π_θ = π_EFT). It is not evidence "
        "that KL gradients remain zero after the actor leaves that point; the tables below report "
        "gradient norms, not just loss values.",
        "",
        "## Snapshots (mean over agents, first minibatch)",
        "",
    ]
    for s in snapshots:
        lines.append(
            "- %s: L_PPO=%.6g  KL=%.6g  β·KL=%.6g  ||∇L_PPO||=%.6g  ||∇(β·KL)||=%.6g  ratio=%s  throwaway_step_Δθ=%s"
            % (
                s["tag"], s["mean_L_PPO_surrogate"], s["mean_KL"], s["mean_beta_times_KL"],
                s["mean_grad_l2_PPO_policy"], s["mean_grad_l2_beta_KL"],
                s["mean_ratio_grad_betaKL_over_PPO"],
                (s.get("step_on_copy") or {}).get("param_l2_delta"),
            )
        )
    lines += ["", "## Throwaway PPO updates from init", ""]
    for rec in updates:
        if not rec:
            continue
        lines.append(
            "- update %s: L_PPO=%.6g  KL=%.6g  ||∇L_PPO||=%.6g  ||∇(β·KL)||=%.6g  ratio=%s  epoch_mean_Δθ=%s"
            % (
                rec.get("update_index"), rec["L_PPO_surrogate"], rec["KL"],
                rec["grad_l2_PPO_policy"]["l2"], rec["grad_l2_beta_KL"]["l2"],
                rec["ratio_grad_betaKL_over_PPO"], rec.get("mean_param_l2_delta_this_epoch"),
            )
        )
    lines += ["", "This diagnostic does not enter the development-gate decision.", ""]
    md = "\n".join(lines) + "\n"
    (OUT / "BETA_DIAGNOSTIC.md").write_text(md, encoding="utf-8")
    log("WROTE diagnostic")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
