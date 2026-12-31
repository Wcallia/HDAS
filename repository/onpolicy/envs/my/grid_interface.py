# -*- coding: utf-8 -*-
"""M-agnostic (variable edge-server count) interface for one H-DAS policy.

Motivation
----------
The native H-DAS observation and action interfaces depend on the number of edge
servers ``M``:

  observation = [i, e, tau, q] + power_gain[0..M-1] + cloud_load[0..C-1]
                + [posx, posy, velx, vely]
  action      = 0 local, 1..M edge, M+1..M+C cloud

A single policy therefore cannot consume two different ``M`` values without an
interface change.  This module implements the minimal change: pad the edge
dimension to a fixed width ``MM = max_servers`` (MM >= M) and mask the padding.

  padded observation = [i, e, tau, q] + power_gain[0..M-1] + 0*(MM-M)
                       + cloud_load[0..C-1] + [posx, posy, velx, vely]
  padded action      = 0 local, 1..MM edge, MM+1..MM+C cloud
                       (MM-M phantom edge slots are always masked out)

When ``max_servers <= M`` every function is an identity (legacy bit-identical).
The padding is applied at the environment boundary, so the world / core / masks
keep their native M and existing frozen results are unaffected.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

OBS_PREFIX = 4      # i, e, tau, q
OBS_SUFFIX = 4      # pos_x, pos_y, vel_x, vel_y


def max_servers_of(args_or_world: Any) -> int:
    """Return the configured padded edge width (0 means padding disabled)."""
    if args_or_world is None:
        return 0
    for name in ("max_servers", "_max_servers"):
        value = getattr(args_or_world, name, 0)
        try:
            value = int(value or 0)
        except (TypeError, ValueError):
            value = 0
        if value > 0:
            return value
    return 0


def padded_edge_count(m: int, mm: int) -> int:
    """Edge width actually used by the action/observation interface."""
    return max(int(m), int(mm))


def obs_dim_for(m: int, mm: int, num_clouds: int) -> int:
    return OBS_PREFIX + padded_edge_count(m, mm) + int(num_clouds) + OBS_SUFFIX


def action_dim_for(m: int, mm: int, num_clouds: int) -> int:
    return 1 + padded_edge_count(m, mm) + int(num_clouds)


def pad_observation(obs, m: int, mm: int, num_clouds: int) -> np.ndarray:
    """Pad the edge-server block of one native observation. Identity if mm<=m."""
    obs = np.asarray(obs, dtype=np.float32).ravel()
    if mm <= m:
        return obs
    edge = int(m)
    pad = int(mm) - edge
    if obs.shape[0] != OBS_PREFIX + edge + num_clouds + OBS_SUFFIX:
        raise ValueError(
            "observation width %d does not match native layout for M=%d, C=%d"
            % (obs.shape[0], edge, num_clouds)
        )
    head = OBS_PREFIX + edge
    return np.concatenate(
        [obs[:head], np.zeros(pad, dtype=np.float32), obs[head:]]
    )


def pad_available(mask, m: int, mm: int, num_clouds: int) -> np.ndarray:
    """Pad one native availability mask. Identity if mm<=m.

    Native: [local, edge(1..M), cloud(M+1..M+C)]
    Padded: [local, edge(1..MM), cloud(MM+1..MM+C)] with phantom edges = 0.
    """
    mask = np.asarray(mask, dtype=np.float32).ravel()
    if mm <= m:
        return mask
    edge = int(m)
    if mask.shape[0] != 1 + edge + num_clouds:
        raise ValueError(
            "mask width %d does not match native layout for M=%d, C=%d"
            % (mask.shape[0], edge, num_clouds)
        )
    out = np.zeros(1 + int(mm) + num_clouds, dtype=np.float32)
    out[0] = mask[0]
    out[1:1 + edge] = mask[1:1 + edge]
    out[1 + int(mm):1 + int(mm) + num_clouds] = mask[1 + edge:]
    return out


def padded_to_native_action(action: int, m: int, mm: int, num_clouds: int) -> int:
    """Map a padded action index back to the native index (-1 = phantom edge)."""
    action = int(action)
    if action == 0:
        return 0
    if 1 <= action <= m:
        return action
    if mm + 1 <= action <= mm + num_clouds:
        return m + 1 + (action - mm - 1)
    return -1


def native_to_padded_action(action: int, m: int, mm: int, num_clouds: int) -> int:
    """Map a native action index into the padded interface (for diagnostics/tests)."""
    action = int(action)
    if action == 0:
        return 0
    if 1 <= action <= m:
        return action
    if m + 1 <= action <= m + num_clouds:
        return mm + 1 + (action - m - 1)
    raise ValueError("native action %d out of range for M=%d, C=%d" % (action, m, num_clouds))


def pad_context(context: dict, worlds: Sequence[Any], mm: int) -> dict:
    """Pad per-action actor-context arrays to the padded action width.

    Only the keys that are indexed by action are touched; scalar per-agent keys
    are left untouched.  ``eft`` keeps NaN for phantom slots (fixed-prior path)
    or 0.0 (learned path), and ``eft_fallback_action`` is remapped.
    """
    if mm <= 0:
        return context
    n = len(worlds)
    cloud_counts = [len(getattr(w, "clouds", []) or []) for w in worlds]
    native_m = [int(getattr(w, "num_servers", len(getattr(w, "servers", [])))) for w in worlds]
    if not any(mm > m for m in native_m):
        return context
    padded_dims = [1 + max(m, mm) + c for m, c in zip(native_m, cloud_counts)]

    def _pad_last(value, fill):
        arr = np.asarray(value)
        out_shape = list(arr.shape)
        out_shape[1] = max(padded_dims)
        out = np.full(out_shape, fill, dtype=arr.dtype)
        for i in range(n):
            m, c = native_m[i], cloud_counts[i]
            out[i, 0] = arr[i, 0]
            out[i, 1:1 + m] = arr[i, 1:1 + m]
            out[i, 1 + mm:1 + mm + c] = arr[i, 1 + m:1 + m + c]
        return out

    if "eft" in context and context["eft"] is not None:
        # NaN marks "no legal/unbound EFT" for the fixed-prior path; the learned
        # path uses 0 as "invalid".  Phantom edge slots must never be chosen, and
        # they are masked anyway, so either fill is inert.
        arr = np.asarray(context["eft"])
        fill = np.nan if (arr.dtype.kind == "f" and np.isnan(arr).any()) else 0.0
        context["eft"] = _pad_last(arr, fill)
    if "placement_cost_feat" in context and context["placement_cost_feat"] is not None:
        context["placement_cost_feat"] = _pad_last(context["placement_cost_feat"], 0.0)
    if "soft_dag" in context and context["soft_dag"] is not None:
        context["soft_dag"] = _pad_last(context["soft_dag"], 0.0)
    if "eft_fallback_action" in context and context["eft_fallback_action"] is not None:
        fb = np.asarray(context["eft_fallback_action"])
        out = np.zeros_like(fb)
        for i in range(n):
            out[i, 0] = float(native_to_padded_action(
                int(round(float(fb[i, 0]))), native_m[i], mm, cloud_counts[i]))
        context["eft_fallback_action"] = out
    return context


def rebuild_servers(world, m: int) -> None:
    """Rebuild the world's edge-server list for a new episode with M=m servers.

    Mirrors ``simple_spread.make_world``: same frequency range, ids, queue
    objects and communication range.  Server positions are assigned later by
    ``reset_world`` (which runs after the per-episode grid mix).
    """
    from onpolicy.envs.my.core import MecServer

    m = int(m)
    if m < 1:
        raise ValueError("num_servers must be >= 1")
    args = getattr(world, "_scenario_args", None)
    lo = float(getattr(args, "edge_freq_min", 2.0))
    hi = float(getattr(args, "edge_freq_max", 10.0))
    if m == 1:
        freqs = [0.5 * (lo + hi)]
    else:
        freqs = np.linspace(lo, hi, m).tolist()

    servers = []
    for i, freq_ghz in enumerate(freqs):
        server = MecServer(float(freq_ghz) * 1e9)
        server.name = "UAV %d" % (i + 1)
        server.type = "server"
        server.id = i + 1
        server.priority_server.server_id = server.id
        server.size = 0.25
        server.com_range = float(getattr(world, "edge_communication_range", 160.0))
        servers.append(server)

    world.servers = servers
    world.num_servers = m
    world.edge_freqs_ghz = list(freqs)
    world.server_freq_ghz = hi
    for ci, cloud in enumerate(getattr(world, "clouds", []) or []):
        cloud.id = m + 1 + ci
        cloud.priority_server.server_id = cloud.id
