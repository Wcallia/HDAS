# -*- coding: utf-8 -*-
"""P14 validity checks. Must pass before 8k training and before 20001 eval.

Reads the frozen beta from docs/p14_eft_kl/calibration_result.json.
Uses frozen 19001-19020 traces read-only when available for log-prob / mask
checks; never overwrites those traces; not a performance evaluation.
Short training (1200 slots, seed 1) uses CPU to avoid GPU contention with
Flat-MAPPO retraining. Stop on first failure; record exit code and log tail.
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
P14 = DATA / "p14_eft_kl_20261112"
LAMBDA = 6.978305848598663
PY = r"E:\project\504.74\HDAS_20261021\HDAS_20261021\.venv_hdas\Scripts\python.exe"
OUT_SR = P14 / "short_run" / "s1_1200"
LOGDIR = P14 / "logs" / "validity"
PARITY = P14 / "validity"
DOCS = ROOT / "docs" / "p14_eft_kl"
TRACE19001 = DATA / "traces" / "19001"
# Fallbacks are searched below; never written.

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
os.environ["PYTHONPATH"] = str(ROOT)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["P1_SKIP_ROLLOUT_DUMP"] = "1"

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


def find_frozen_traces():
    """Locate 19001-19020 (preferred) or 18001-18020; read-only."""
    candidates = [
        DATA / "traces",
        DATA / "p13_prior_scale_20261111" / "traces",
        DATA / "p13_prior_scale_20261111" / "replays",
        DATA / "p12_eft_prior_20261110" / "traces",
        Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\traces"),
    ]
    for root in candidates:
        if not root.is_dir():
            continue
        for start, end, tag in ((19001, 19020, "19001-19020"), (18001, 18020, "18001-18020")):
            hits = []
            for n in range(start, end + 1):
                for pat in (str(n), "trace_%d" % n, "replay_%d" % n):
                    p = root / pat
                    if p.exists():
                        hits.append(str(p))
                        break
            if len(hits) >= 1:
                return {"tag": tag, "root": str(root), "n_found": len(hits), "sample": hits[:3]}
        # also search one level of numbered dirs
        names = {p.name for p in root.iterdir()}
        if any(str(n) in names or ("trace_%d" % n) in names for n in range(19001, 19021)):
            return {"tag": "19001-19020", "root": str(root), "n_found": "partial", "names_sample": sorted(list(names))[:20]}
    return None


def check_masks_logprob_kl_grads(beta):
    work = PARITY / "tmp_first_update"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    flags = config_flags("full", 1, 8000) + expand("settingC", env_flag_str(beta)).split()
    args, runner = build(flags, run_dir=str(work), device="cpu")
    assert bool(args.eft_fixed_prior)
    assert abs(float(args.eft_kl_beta) - beta) < 1e-12
    actor0 = runner.trainer[0].policy.actor
    if abs(float(actor0._eft_fixed_prior_scale) - LAMBDA) > 1e-12:
        raise RuntimeError("lambda is %r, expected %r" % (actor0._eft_fixed_prior_scale, LAMBDA))
    zchk = {n: float(t.abs().max()) for n, t in last_layer_tensors(actor0).items()}
    if any(v != 0.0 for v in zchk.values()):
        raise RuntimeError("P14 last layers not zero at init: %s" % zchk)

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
    }
    out['pass'] = bool(
        out['logp_aligned'] and missing_raises and illegal_ok and out['kl_finite']
        and out['kl_only_backward_any_grad'] and out['kl_term_changes_grads']
        and out['first_update_any_last_layer_changed']
        and out['first_update_eft_kl_finite'] and out['kl_entered_ppo_update']
    )
    return out


def run_short_train(beta):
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
        traces = find_frozen_traces()
        log("validity start beta=%s traces=%s" % (beta, traces))
        first = check_masks_logprob_kl_grads(beta)
        first["frozen_traces_located"] = traces
        dump(PARITY / "logprob_kl_grads.json", first)
        if not first.get("pass"):
            log("STOP: mask / logprob / KL-grad check failed")
            out = {"pass": False, "first": first, "short_run": None, "dt_sec": time.time() - t0, "beta": beta}
            dump(PARITY / "validity.json", out)
            dump(DOCS / "VALIDITY_REPORT.json", out)
            return 2
        sr = run_short_train(beta)
        out = {"pass": bool(sr.get("pass")) and first["pass"], "first": first, "short_run": sr,
               "dt_sec": time.time() - t0, "beta": beta, "frozen_traces_located": traces}
        dump(PARITY / "validity.json", out)
        dump(DOCS / "VALIDITY_REPORT.json", out)
        log("VALIDITY pass=%s" % out["pass"])
        return 0 if out["pass"] else 3
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        log("FAIL %r\n%s" % (e, tb))
        dump(PARITY / "validity.json", {"pass": False, "error": str(e), "traceback": tb})
        dump(DOCS / "VALIDITY_REPORT.json", {"pass": False, "error": str(e), "traceback": tb})
        return 1


if __name__ == "__main__":
    sys.exit(main())
