    
import time
from pathlib import Path
import wandb
import os
import numpy as np
from itertools import chain
import torch

from onpolicy.utils.util import update_linear_schedule
from onpolicy.runner.separated.base_runner import Runner
import imageio
import warnings

def _t2n(x):
    return x.detach().cpu().numpy()


def apply_gru_hidden_state_lifecycle(rnn_states, rnn_states_critic, dones, recurrent_N, hidden_size,
                                     joined=None):
    """H-DAS GRU hidden-state lifecycle (ported from evaluated_legacy; round-1 R1 LSTM comment).

    * Episode termination is the only event that clears recurrent state.
    * Temporary loss of edge connectivity is represented by the action mask
      (edge actions become inadmissible, local stays admissible) and does NOT
      reset the GRU state; on reconnection the policy continues from the
      retained state.
    * ``joined`` (optional bool array [n_envs, n_agents]) marks IMRs that join
      mid-episode; their actor/critic GRU states are zero-initialised.  The
      current environment has a fixed IMR set, so this is None in all runs.
    """
    rnn_states[dones == True] = np.zeros(((dones == True).sum(), recurrent_N, hidden_size), dtype=np.float32)
    rnn_states_critic[dones == True] = np.zeros(((dones == True).sum(), recurrent_N, hidden_size), dtype=np.float32)
    if joined is not None:
        joined = np.asarray(joined, dtype=bool)
        rnn_states[joined] = 0.0
        rnn_states_critic[joined] = 0.0
    masks = np.ones((*dones.shape, 1), dtype=np.float32)
    masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)
    return rnn_states, rnn_states_critic, masks

class MECRunner(Runner):
    def __init__(self, config):
        super(MECRunner, self).__init__(config)
        
        # --- AMLAS-HD: Meta-Controller ---
        if getattr(self.all_args, 'use_meta_controller', False):
            from onpolicy.algorithms.utils.meta_controller import MetaController
            self.meta_controller = MetaController(
                meta_state_dim=4,
                hidden_dim=64,
                lr=getattr(self.all_args, 'meta_lr', 5e-5),
                q_th_high=getattr(self.all_args, 'meta_q_th_high', 0.8),
                q_th_low=getattr(self.all_args, 'meta_q_th_low', 0.3),
                update_interval=getattr(self.all_args, 'meta_update_interval', 10),
                device=self.device
            )
            self._meta_state_buffer = []  # For storing transition
        else:
            self.meta_controller = None
       
    def run(self):
        if bool(getattr(self.all_args, 'c0_r1_protocol', False)):
            return self.run_c0_r1()
        self.warmup()

        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads
        
        interval_success = 0
        interval_fail = 0

        for episode in range(episodes):
            if self.use_linear_lr_decay:
                for agent_id in range(self.num_agents):
                    self.trainer[agent_id].policy.lr_decay(episode, episodes)

            episode_inference_latencies = []  # 收集每个 step 的推理延迟

            for step in range(self.episode_length):
                # --- AMLAS-HD: Meta-Controller Action ---
                alpha_cloud = getattr(self.all_args, 'fixed_alpha_cloud', None)
                beta_balance = 0
                meta_state = None
                if self.meta_controller is not None:
                    try:
                        world = self.envs.envs[0].world  # 取第一个环境的状态近似宏观状态
                        meta_state = self.meta_controller.build_meta_state(world)
                        alpha_cloud, beta_balance = self.meta_controller.get_action(meta_state)
                        self._meta_state_buffer = [meta_state, alpha_cloud, beta_balance]
                    except Exception:
                        pass

                # Sample actions (with inference latency timing)
                infer_start = time.perf_counter()
                if self.algorithm_name == "local":
                    values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env = self.collect_local(step)
                elif self.algorithm_name == "random":
                    values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env = self.collect_random(step)
                elif self.algorithm_name == "greedy":
                    values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env = self.collect_greedy(step)
                elif self.algorithm_name == "heft":
                    values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env = self.collect_heft(step)
                elif self.algorithm_name == "greedy-cloud":
                    values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env = self.collect_greedy_cloud(step)
                else:
                    values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env = self.collect(step, alpha_cloud)
                infer_end = time.perf_counter()
                step_latency_ms = (infer_end - infer_start) * 1000.0
                episode_inference_latencies.append(step_latency_ms)
                    
                # Obser reward and next obs
                obs, shared_obs, rewards, dones, infos, available_actions = self.envs.step(actions_env)

                if self.meta_controller is not None and self._meta_state_buffer:
                    world = self.envs.envs[0].world
                    next_meta = self.meta_controller.build_meta_state(world)
                    state, alpha, beta = self._meta_state_buffer
                    system_reward = float(np.asarray(infos, dtype=np.float32)[:, :, 13].mean())
                    self.meta_controller.store_transition(state, alpha, beta, system_reward,
                                                         next_meta, bool(np.all(dones)))
                    current_total_step = episode * self.episode_length + step
                    if self.meta_controller.should_update(current_total_step):
                        self.meta_controller.update()

                if self.use_wandb:
                    infos_np = np.array(infos, dtype=np.float32)
                    og_agents = infos_np[:, :, 2].mean(axis=0)
                    energy_agents = infos_np[:, :, 0].mean(axis=0)
                    time_agents = infos_np[:, :, 1].mean(axis=0)
                    action_agents = infos_np[:, :, 3].mean(axis=0)
                    offload_ids = infos_np[:, :, 4].mean(axis=0)
                    trans_rates = infos_np[:, :, 5].mean(axis=0)
                    ag_utilities = infos_np[:, :, 8].mean(axis=0)
                    ser_utilities = infos_np[:, :, 9].mean(axis=0)
                    utility_totals = infos_np[:, :, 10].mean(axis=0)

                    # === 记录三层奖励 ===
                    try:
                        # 提取追加的 L1, L2, L3 奖励
                        r_task_mean = float(infos_np[:, :, 11].mean())
                        r_workflow_mean = float(infos_np[:, :, 12].mean())
                        r_sys = float(infos_np[:, :, 13].mean())  # 使用 environment.py 中追加的第 13 维
                    except IndexError:
                        r_task_mean = 0.0
                        r_workflow_mean = 0.0
                        r_sys = 0.0

                    og_global = float(og_agents.sum())
                    log_dict = {"objective/OG_global": og_global}
                    
                    log_dict["reward_layers/L1_task"] = r_task_mean
                    log_dict["reward_layers/L2_workflow"] = r_workflow_mean
                    log_dict["reward_layers/L3_system"] = r_sys

                    # === AMLAS-HD 工作流扩展指标 (§5.1.6) ===
                    try:
                        world = self.envs.envs[0].world
                        if hasattr(world, 'workflow_manager') and world.workflow_manager is not None:
                            wf_stats = world.workflow_manager.get_stats()
                            log_dict["workflow/WSR"] = float(wf_stats['deadline_meet_rate'])
                            log_dict["workflow/avg_makespan"] = float(wf_stats['avg_makespan'])
                        log_dict["workflow/CUR"] = float(world.get_cloud_utilization_rate())
                        log_dict["workflow/ELBI"] = float(world.get_edge_load_balance_index())
                        log_dict["workflow/CDC"] = float(world.get_cross_device_communication())
                    except Exception:
                        pass

                    for aid in range(self.num_agents):
                        log_dict[f"objective/OG_agent_{aid}"] = float(og_agents[aid])
                        log_dict[f"cost/energy_agent_{aid}"] = float(energy_agents[aid])
                        log_dict[f"cost/time_agent_{aid}"] = float(time_agents[aid])
                        log_dict[f"action/agent_{aid}"] = float(action_agents[aid])
                        log_dict[f"action/offload_s_id_{aid}"] = float(offload_ids[aid])
                        log_dict[f"net/trans_rate_agent_{aid}"] = float(trans_rates[aid])
                        log_dict[f"objective/ag_utility_agent_{aid}"] = float(ag_utilities[aid])
                        log_dict[f"objective/ser_utility_agent_{aid}"] = float(ser_utilities[aid])
                        log_dict[f"objective/utility_total_agent_{aid}"] = float(utility_totals[aid])
                    
                    # Accumulate failure stats
                    step_success = infos_np[:, 0, 6].sum()
                    step_fail = infos_np[:, 0, 7].sum()
                    interval_success += step_success
                    interval_fail += step_fail

                    current_total_step = episode * self.episode_length + step
                    if (current_total_step + 1) % 100 == 0:
                        total = interval_success + interval_fail
                        rate = interval_success / total if total > 0 else 0.0
                        log_dict['failure/interval_success'] = float(interval_success)
                        log_dict['failure/interval_fail'] = float(interval_fail)
                        log_dict['failure/interval_success_rate'] = float(rate)
                        interval_success = 0
                        interval_fail = 0

                    log_dict['perf/inference_latency_ms'] = step_latency_ms
                    wandb.log(log_dict, step=current_total_step)

                data = obs, shared_obs, rewards, dones, infos, available_actions, values, actions, action_log_probs, rnn_states, rnn_states_critic
                
                # insert data into buffer
                self.insert(data)

            # compute return and update network
            self._store_region_slots(self.episode_length)  # bootstrap state S_T
            self.compute()
            train_infos = self.train()
            
            # post process
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads
            
            if hasattr(self, 'envs') and hasattr(self.envs, 'envs') and len(getattr(self.envs, 'envs')) > 0:
                try:
                    world = self.envs.envs[0].world
                    if hasattr(world, 'workflow_manager') and world.workflow_manager is not None:
                        stats = world.workflow_manager.get_stats()
                        total_stats = world.workflow_manager.get_total_stats()
                        print("\n=== Workflow Execution Stats (This Episode) ===")
                        print(f"Active workflows:    {stats['active']}")
                        print(f"Completed workflows: {stats['completed']}")
                        print(f"Failed workflows:    {stats['failed']}")
                        print(f"Average makespan:    {stats['avg_makespan']:.4f} seconds")
                        print(f"Deadline meet rate:  {stats['deadline_meet_rate'] * 100:.2f}%")
                        
                        print("\n=== Workflow Execution Stats (Total History) ===")
                        print(f"Total Completed:     {total_stats['total_completed']}")
                        print(f"Total Failed:        {total_stats['total_failed']}")
                        print(f"Average makespan:    {total_stats['total_avg_makespan']:.4f} seconds")
                        print(f"Deadline meet rate:  {total_stats['total_deadline_meet_rate'] * 100:.2f}%")
                        
                    vis = getattr(self.envs.envs[0].world, 'visualizer', None)
                    if vis is not None and hasattr(vis, 'render_fail_mean_over_episodes'):
                         pass
                except Exception:
                    pass

            # === Inference Latency Summary ===
            if episode_inference_latencies:
                mean_lat = np.mean(episode_inference_latencies)
                std_lat = np.std(episode_inference_latencies)
                p50_lat = np.percentile(episode_inference_latencies, 50)
                p99_lat = np.percentile(episode_inference_latencies, 99)
                print(f"\n=== Inference Latency (Episode {episode}) ===")
                print(f"Mean: {mean_lat:.3f} ms | Std: {std_lat:.3f} ms | P50: {p50_lat:.3f} ms | P99: {p99_lat:.3f} ms")
                if self.use_wandb:
                    epi_end_step = (episode + 1) * self.episode_length - 1
                    wandb.log({
                        'perf/episode_mean_latency_ms': mean_lat,
                        'perf/episode_p50_latency_ms': p50_lat,
                        'perf/episode_p99_latency_ms': p99_lat,
                    }, step=epi_end_step)
            
            # save model
            if (episode % self.save_interval == 0 or episode == episodes - 1):
                self.save()

            infos = np.array(infos)
            infos_avg = infos.mean(axis=0)
            # log information
            if episode % self.log_interval == 0:
                end = time.time()
                print("\n Scenario {} Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.\n"
                        .format(self.all_args.scenario_name,
                                self.algorithm_name,
                                self.experiment_name,
                                episode,
                                episodes,
                                total_num_steps,
                                self.num_env_steps,
                                int(total_num_steps / (end - start))))

                if self.env_name == "MEC":
                    for agent_id in range(self.num_agents):
                        idv_rews = []
                        train_infos[agent_id].update({"epi_energy": infos_avg[agent_id][0]})
                        train_infos[agent_id].update({"epi_latency": infos_avg[agent_id][1]})
                        train_infos[agent_id].update({"utility_total": infos_avg[agent_id][10]})
                        # train_infos[agent_id].update({'individual_rewards': np.mean(idv_rews)})
                        train_infos[agent_id].update({"average_episode_rewards": np.mean(self.buffer[agent_id].rewards) * self.episode_length})
                self.log_train(train_infos, total_num_steps)

            # eval
            if episode % self.eval_interval == 0 and self.use_eval:
                self.eval(total_num_steps)

    # ---------- H-DAS revision (R1-4): consistent GRC grouping ----------
    def _uses_region_slots(self):
        if not getattr(self.all_args, 'use_hierarchical_critic', True):
            return False
        if getattr(self.all_args, 'legacy_region_grouping', False):
            return False
        critic = getattr(self.trainer[0].policy, 'critic', None)
        return hasattr(critic, 'regional_cap')

    def _compute_region_slots(self):
        """Region slots for every parallel env: [n_envs, M, q] (no envs[0] sharing)."""
        from onpolicy.envs.my.core import assign_dynamic_regions
        cap = self.trainer[0].policy.critic.regional_cap
        num_servers = self.trainer[0].policy.critic.num_servers
        out = np.full((self.n_rollout_threads, num_servers, cap), -1, dtype=np.int64)
        envs = getattr(self.envs, 'envs', None)
        if envs is None:
            raise RuntimeError("GRC region slots require in-process envs (DummyVecEnv); "
                               "use --n_rollout_threads 1 or a vec env exposing .envs")
        for i in range(self.n_rollout_threads):
            world = envs[i].world
            _ids, _valid, _active, slots = assign_dynamic_regions(world.agents, world.servers, cap)
            m = min(num_servers, slots.shape[0])
            out[i, :m] = slots[:m]
        return out

    def _store_region_slots(self, index):
        if not self._uses_region_slots():
            return None
        slots = self._compute_region_slots()
        for agent_id in range(self.num_agents):
            self.buffer[agent_id].set_region_slots(index, slots)
        return slots


    def run_c0_r1(self):
        """C0-R1 training: stop arrivals at horizon, drain to deadlines, PPO every episode_length
        slots with bootstrap across non-terminal chunk boundaries; WSR diagnostic reward in env.
        Budget = num_env_steps counts every env.step including drain. H-DAS and Flat share this path.
        """
        from onpolicy.envs.my.c0_r1_protocol import is_episode_done, update_episode_done
        self.warmup()
        start = time.time()
        budget = int(self.num_env_steps)
        chunk = int(self.episode_length)
        total_slots = 0
        train_episodes_completed = 0  # true terminals
        ppo_updates = 0
        workflows_seen = 0
        diag_path = Path(getattr(self.all_args, 'c0_r1_diag_log', '') or '')
        if str(diag_path):
            diag_path.parent.mkdir(parents=True, exist_ok=True)

        # P8: optional HDAS_TRAIN_DIAG (env flag) — read-only logging, no RNG
        try:
            from onpolicy.utils import train_diag as _train_diag
            _td_on = _train_diag.enabled()
            if _td_on:
                _train_diag.diag_dir(self.run_dir)
        except Exception:
            _td_on = False
        _td_action_counts = None

        # Ensure protocol installed on live envs (make_world may have done it)
        for e in getattr(self.envs, 'envs', []):
            w = getattr(e, 'world', None)
            if w is not None and bool(getattr(self.all_args, 'c0_r1_protocol', False)):
                from onpolicy.envs.my.c0_r1_protocol import install_on_world, on_reset
                install_on_world(w, self.all_args)
                on_reset(w, self.all_args)

        while total_slots < budget:
            chunk_steps = 0
            last_dones = None
            for step in range(chunk):
                if total_slots >= budget:
                    break
                alpha_cloud = getattr(self.all_args, 'fixed_alpha_cloud', None)
                if self.meta_controller is not None:
                    try:
                        world = self.envs.envs[0].world
                        meta_state = self.meta_controller.build_meta_state(world)
                        alpha_cloud, beta_balance = self.meta_controller.get_action(meta_state)
                        self._meta_state_buffer = [meta_state, alpha_cloud, beta_balance]
                    except Exception:
                        pass

                values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env = \
                    self.collect(step, alpha_cloud)

                obs, shared_obs, rewards, dones, infos, available_actions = self.envs.step(actions_env)
                last_dones = dones
                data = obs, shared_obs, rewards, dones, infos, available_actions, values, actions, action_log_probs, rnn_states, rnn_states_critic
                self.insert(data)
                total_slots += 1
                chunk_steps += 1

                # P8 train_diag: accumulate true-decision action counts (no RNG / no file I/O here)
                if _td_on:
                    try:
                        import numpy as _np
                        if _td_action_counts is None:
                            _td_action_counts = {}
                        # Prefer buffer decision_masks at the step just written
                        for _aid, _buf in enumerate(self.buffer):
                            a = _np.asarray(_buf.actions[(_buf.step - 1) % max(_buf.episode_length, 1)]).reshape(-1)
                            if getattr(_buf, 'decision_masks', None) is not None:
                                dm = _np.asarray(_buf.decision_masks[(_buf.step - 1) % max(_buf.episode_length, 1)]).reshape(-1)
                                if dm.shape[0] == a.shape[0]:
                                    a = a[dm > 0.5]
                            for _v in a.tolist():
                                k = str(int(_v))
                                _td_action_counts[k] = _td_action_counts.get(k, 0) + 1
                    except Exception:
                        pass

                # Track admissions for accounting
                try:
                    w = self.envs.envs[0].world
                    update_episode_done(w)
                    if getattr(w, '_c0_r1_admitted_ids', None) is not None:
                        workflows_seen = max(workflows_seen, len(w._c0_r1_admitted_ids))
                except Exception:
                    pass

                # True terminal: vec-env will auto-reset; count episode
                if bool(np.all(dones)):
                    train_episodes_completed += 1
                    # optional diag dump per terminal
                    if str(diag_path):
                        try:
                            w = self.envs.envs[0].world
                            # After auto-reset, protocol state is from NEW episode; log from infos if needed.
                            pass
                        except Exception:
                            pass
                    if _td_on:
                        try:
                            # Prefer cached reward_info from last step (pre-reset); fall back to world attrs.
                            w = self.envs.envs[0].world
                            info = getattr(w, '_c0_r1_reward_info', None) or {}
                            team_R = info.get('team_return', getattr(w, '_c0_r1_team_return', None))
                            N = info.get('N', getattr(w, '_c0_r1_N', None))
                            suc = info.get('success_count', getattr(w, '_c0_r1_success_count', None))
                            # If auto-reset already zeroed world, team_R may be 0; still record slots marker.
                            _train_diag.log_episode(
                                self.run_dir,
                                total_slots=total_slots,
                                team_R=team_R,
                                N=N,
                                success_count=suc,
                                episode_done=True,
                                true_episodes=train_episodes_completed,
                            )
                        except Exception:
                            pass
                    # Continue filling chunk with the new episode (standard) until chunk full or budget

            if chunk_steps <= 0:
                break

            # If chunk incomplete because budget ended mid-chunk, still update on filled steps only
            # by requiring full chunk for PPO (skip partial tail) — avoids GAE on garbage.
            if chunk_steps < chunk and total_slots >= budget:
                # discard partial: do not train on incomplete buffer
                break

            # Bootstrap: compute() uses V(s_T). masks[-1]==0 only if last transition was true terminal.
            self._store_region_slots(self.episode_length)
            self.compute()
            train_infos = self.train()
            ppo_updates += 1

            if _td_on:
                try:
                    _train_diag.log_ppo_update(
                        self.run_dir,
                        update_idx=ppo_updates,
                        env_steps=total_slots,
                        agents_info=[{k: float(v) for k, v in x.items()} for x in train_infos],
                        action_prop_chunk=dict(_td_action_counts) if _td_action_counts else {},
                    )
                    # also dump step-aggregated props snapshot
                    import numpy as _np
                    counts = dict(_td_action_counts) if _td_action_counts else {}
                    n_dec = int(sum(counts.values()))
                    props = {k: (v / n_dec if n_dec else 0.0) for k, v in counts.items()}
                    _train_diag.log_step_actions(
                        self.run_dir,
                        total_slots=total_slots,
                        actions=_np.array([int(k) for k, v in counts.items() for _ in range(v)]) if n_dec else _np.array([]),
                        decision_masks=None,
                    )
                    # write proportions explicitly
                    from onpolicy.utils.train_diag import diag_dir, _append
                    dd = diag_dir(self.run_dir)
                    if dd is not None:
                        _append(dd / 'action_props_by_update.jsonl', {
                            'update': ppo_updates,
                            'env_steps': total_slots,
                            'n_decision_actions': n_dec,
                            'action_counts': counts,
                            'action_proportions': props,
                        })
                    _td_action_counts = {}
                except Exception:
                    pass

            # Logging
            if ppo_updates % max(1, int(getattr(self.all_args, 'log_interval', 1))) == 0:
                end = time.time()
                print(
                    f"[C0-R1] slots={total_slots}/{budget} ppo_updates={ppo_updates} "
                    f"true_episodes={train_episodes_completed} workflows_seen~={workflows_seen} "
                    f"FPS={int(total_slots / max(end-start, 1e-6))}",
                    flush=True,
                )
                try:
                    w = self.envs.envs[0].world
                    print(
                        f"  world.time={getattr(w,'time',None)} N={getattr(w,'_c0_r1_N',None)} "
                        f"team_R={getattr(w,'_c0_r1_team_return',None)} "
                        f"drain_end={getattr(w,'_c0_r1_drain_end_slot',None)} "
                        f"ep_done={getattr(w,'_c0_r1_episode_done',None)}",
                        flush=True,
                    )
                except Exception:
                    pass

            # Periodic checkpoint by slots
            save_every = int(getattr(self.all_args, 'c0_r1_save_every_slots', 4000) or 0)
            if save_every > 0 and total_slots % save_every < chunk:
                try:
                    self.save()
                    # Snapshot models for per-checkpoint eval
                    import shutil
                    snap = Path(str(self.save_dir)) / f"checkpoint_slots_{total_slots}"
                    snap.mkdir(parents=True, exist_ok=True)
                    for f in Path(str(self.save_dir)).glob("*"):
                        if f.is_file() and f.suffix in (".pt", ".json", ".pickle", ".pkl"):
                            shutil.copy2(f, snap / f.name)
                    (snap / "slots.txt").write_text(str(total_slots), encoding="utf-8")
                except Exception as exc:
                    print("save warning:", exc, flush=True)

        # final save
        try:
            self.save()
        except Exception:
            pass
        p1_stats = None
        try:
            if self.trainer:
                p1_stats = getattr(self.trainer[0], '_p1_decision_stats', None)
                if p1_stats is not None:
                    p1_stats = dict(p1_stats)
                    p1_stats['p1_actor_decision_mask'] = bool(getattr(self.all_args, 'p1_actor_decision_mask', False))
        except Exception:
            p1_stats = None
        summary = dict(
            protocol="c0_r1",
            total_slots=total_slots,
            budget=budget,
            ppo_updates=ppo_updates,
            train_episodes_completed=train_episodes_completed,
            workflows_seen_approx=workflows_seen,
            wall_seconds=time.time() - start,
            gamma=float(getattr(self.all_args, 'gamma', None)),
            p1_decision_stats=p1_stats,
        )
        try:
            outp = Path(str(self.run_dir)) / "c0_r1_train_summary.json"
            outp.write_text(__import__('json').dumps(summary, indent=2), encoding='utf-8')
        except Exception:
            pass
        print("[C0-R1] finished", summary, flush=True)
        return summary


    def warmup(self):
        # reset env
        obs, share_obs, available_actions = self.envs.reset()

        share_obs = []
        for o in obs:
            share_obs.append(list(chain(*o)))
        share_obs = np.array(share_obs)

        for agent_id in range(self.num_agents):
            if not self.use_centralized_V:
                share_obs = np.array(list(obs[:, agent_id]))
            self.buffer[agent_id].share_obs[0] = share_obs.copy()
            self.buffer[agent_id].obs[0] = np.array(list(obs[:, agent_id])).copy()
            self.buffer[agent_id].available_actions[0] = available_actions[:, agent_id].copy()

    @torch.no_grad()
    def collect(self, step, alpha_cloud=None):
        values = []
        actions = []
        temp_actions_env = []
        action_log_probs = []
        rnn_states = []
        rnn_states_critic = []

        # H-DAS revision (R1-4): GRC regions per parallel env, stored with the
        # state so that update / bootstrap reuse exactly the same grouping.
        region_slots = self._store_region_slots(step)

        for agent_id in range(self.num_agents):
            self.trainer[agent_id].prep_rollout()

            from onpolicy.utils.actor_context import capture_actor_context
            kwargs = capture_actor_context(self.envs.envs, agent_id, self.all_args, alpha_cloud, available_actions=self.buffer[agent_id].available_actions[step])
            self.buffer[agent_id].set_actor_context(step, kwargs)
            if region_slots is not None:
                kwargs['region_slots'] = region_slots

            # Pre-revision GRC grouping (provenance only): placement labels at
            # rollout, fixed agent-index groups at update (inconsistent).
            if region_slots is None and getattr(self.all_args, 'use_hierarchical_critic', True) \
                    and getattr(self.all_args, 'legacy_region_grouping', False):
                # Faithful to the pre-revision code: any exception (e.g. a None
                # pending_server_id) was silently swallowed and no mapping was passed.
                try:
                    world = getattr(self.envs.envs[0], 'world', None)
                    if world:
                        mapping = [getattr(a, 'pending_server_id', 0) for a in world.agents]
                        mapping = [max(0, min(3, (mid - 1) if mid > 0 else 0)) for mid in mapping]
                        kwargs['agent_server_mapping'] = np.array(mapping)
                except Exception:
                    pass

            value, action, action_log_prob, rnn_state, rnn_state_critic \
                = self.trainer[agent_id].policy.get_actions(self.buffer[agent_id].share_obs[step],
                                                            self.buffer[agent_id].obs[step],
                                                            self.buffer[agent_id].rnn_states[step],
                                                            self.buffer[agent_id].rnn_states_critic[step],
                                                            self.buffer[agent_id].masks[step],
                                                            self.buffer[agent_id].available_actions[step],
                                                            **kwargs)
            # [agents, envs, dim]
            values.append(_t2n(value))
            action = _t2n(action)
            # rearrange action
            if self.envs.action_space[agent_id].__class__.__name__ == 'MultiDiscrete':
                for i in range(self.envs.action_space[agent_id].shape):
                    uc_action_env = np.eye(self.envs.action_space[agent_id].high[i]+1)[action[:, i]]
                    if i == 0:
                        action_env = uc_action_env
                    else:
                        action_env = np.concatenate((action_env, uc_action_env), axis=1)
            elif self.envs.action_space[agent_id].__class__.__name__ == 'Discrete':
                action_env = np.squeeze(np.eye(self.envs.action_space[agent_id].n)[action], 1)
            else:
                raise NotImplementedError

            actions.append(action)
            temp_actions_env.append(action_env)
            action_log_probs.append(_t2n(action_log_prob))
            rnn_states.append(_t2n(rnn_state))
            rnn_states_critic.append( _t2n(rnn_state_critic))

        # [envs, agents, dim]
        actions_env = []
        for i in range(self.n_rollout_threads):
            one_hot_action_env = []
            for temp_action_env in temp_actions_env:
                one_hot_action_env.append(temp_action_env[i])
            actions_env.append(one_hot_action_env)

        values = np.array(values).transpose(1, 0, 2)
        actions = np.array(actions).transpose(1, 0, 2)
        action_log_probs = np.array(action_log_probs).transpose(1, 0, 2)
        rnn_states = np.array(rnn_states).transpose(1, 0, 2, 3)
        rnn_states_critic = np.array(rnn_states_critic).transpose(1, 0, 2, 3)

        return values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env

    def collect_local(self, step):
        values = np.zeros((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        actions = np.zeros((self.n_rollout_threads, self.num_agents, 1), dtype=np.int32) # 0 is local
        action_log_probs = np.zeros((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        rnn_states = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        rnn_states_critic = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        
        # [envs, agents, dim]
        # action index 0 -> local. one-hot: [1, 0, 0, 0, 0] assuming 4 servers
        actions_env = []
        for i in range(self.n_rollout_threads):
            one_hot_action_env = []
            for agent_id in range(self.num_agents):
                # Assumes Discrete action space with size num_servers + 1
                n_actions = self.envs.action_space[agent_id].n
                action_one_hot = np.zeros(n_actions)
                action_one_hot[0] = 1 # Local
                one_hot_action_env.append(action_one_hot)
            actions_env.append(one_hot_action_env)

        return values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env

    def collect_random(self, step):
        values = np.zeros((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        actions = []
        actions_env = []
        action_log_probs = np.zeros((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        rnn_states = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        rnn_states_critic = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)

        # Generate per-thread, per-agent random actions
        actions = np.zeros((self.n_rollout_threads, self.num_agents, 1), dtype=np.int32)
        
        for i in range(self.n_rollout_threads):
            one_hot_action_env = []
            for agent_id in range(self.num_agents):
                n_actions = self.envs.action_space[agent_id].n
                rand_act = np.random.randint(0, n_actions)
                actions[i, agent_id, 0] = rand_act
                
                action_one_hot = np.zeros(n_actions)
                action_one_hot[rand_act] = 1
                one_hot_action_env.append(action_one_hot)
            actions_env.append(one_hot_action_env)

        return values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env

    def collect_greedy(self, step):
        values = np.zeros((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        actions = np.zeros((self.n_rollout_threads, self.num_agents, 1), dtype=np.int32)
        action_log_probs = np.zeros((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        rnn_states = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        rnn_states_critic = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)

        # Server fixed positions
        servers_pos = np.array([
            [250, 250],
            [750, 250],
            [250, 750],
            [750, 750]
        ]) # indices 1, 2, 3, 4 corresponding to array indices 0, 1, 2, 3

        actions_env = []
        for i in range(self.n_rollout_threads):
            one_hot_action_env = []
            for agent_id in range(self.num_agents):
                n_actions = self.envs.action_space[agent_id].n # should be 5
                
                # Get observation
                # Obs structure: [..., pos_x, pos_y, vel_x, vel_y]
                # pos is normalized by 1000.0 from simple_spread.py
                obs = self.buffer[agent_id].obs[step][i]
                pos_x = obs[-4] * 1000.0
                pos_y = obs[-3] * 1000.0
                agent_pos = np.array([pos_x, pos_y])

                # Calculate distances
                dists = np.linalg.norm(servers_pos - agent_pos, axis=1)
                closest_server_idx = np.argmin(dists) # 0 to 3
                
                # Action mapping: 0 is local, 1..4 is server 1..4
                # Greedy: always offload to nearest server
                chosen_action = closest_server_idx + 1
                
                actions[i, agent_id, 0] = chosen_action
                
                action_one_hot = np.zeros(n_actions)
                action_one_hot[chosen_action] = 1
                one_hot_action_env.append(action_one_hot)
            actions_env.append(one_hot_action_env)

        return values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env

    def collect_heft(self, step):
        values = np.zeros((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        actions = np.zeros((self.n_rollout_threads, self.num_agents, 1), dtype=np.int32)
        action_log_probs = np.zeros((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        rnn_states = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        rnn_states_critic = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)

        actions_env = []
        for i in range(self.n_rollout_threads):
            one_hot_action_env = []
            world = getattr(self.envs.envs[i], 'world', None)
            
            for agent_id in range(self.num_agents):
                n_actions = self.envs.action_space[agent_id].n
                
                if world is None:
                    # Fallback to local if world is not accessible
                    chosen_action = 0
                else:
                    agent = world.agents[agent_id]
                    efts = []
                    
                    # 1. Local execution EFT
                    local_eft = float(agent.state.task_e_s) / (agent.action.v_resource_alloc * agent.freq)
                    efts.append((0, local_eft))
                    
                    # 2. Edge execution EFT
                    nearest_sid = None
                    min_dist = float('inf')
                    for s in world.servers:
                        d = agent.state.distance_to_server.get(s.id, float('inf')) if agent.state.distance_to_server else float('inf')
                        if d < min_dist:
                            min_dist = d
                            nearest_sid = s.id
                            
                        trans_rate = 1e6
                        if s.id in getattr(agent.state, 'power_gain', {}):
                            ratio = world.bandwidth
                            trans_rate = ratio * np.log2(1 + (agent.action.v_resource_alloc * agent.state.trans_pow * agent.state.power_gain[s.id] / world.b_noise_InW))
                        
                        trans_t = (float(agent.state.task_i_s) * 8000 / trans_rate) if trans_rate > 0 else float('inf')
                        
                        queue_workload = sum([t['task'].remaining_computation for q in s.priority_server.priority_queues.values() for t in q])
                        wait_t = queue_workload / s.priority_server.total_computation_power
                        exec_t = float(agent.state.task_e_s) / s.freq
                        
                        edge_eft = trans_t + wait_t + exec_t
                        efts.append((s.id, edge_eft))
                        
                    # 3. Cloud execution EFT
                    if hasattr(world, 'clouds') and len(world.clouds) > 0:
                        trans_rate_nearest = 1e6
                        if nearest_sid is not None and nearest_sid in getattr(agent.state, 'power_gain', {}):
                            ratio = world.bandwidth
                            trans_rate_nearest = ratio * np.log2(1 + (agent.action.v_resource_alloc * agent.state.trans_pow * agent.state.power_gain[nearest_sid] / world.b_noise_InW))
                        trans_t_nearest = (float(agent.state.task_i_s) * 8000 / trans_rate_nearest) if trans_rate_nearest > 0 else float('inf')
                        
                        for c_idx, c in enumerate(world.clouds):
                            backhaul_delay = 2 * c.cloud_latency
                            queue_workload = sum([t['task'].remaining_computation for q in c.priority_server.priority_queues.values() for t in q])
                            wait_t = queue_workload / c.priority_server.total_computation_power
                            exec_t = float(agent.state.task_e_s) / c.freq
                            
                            cloud_eft = trans_t_nearest + backhaul_delay + wait_t + exec_t
                            action_idx = len(world.servers) + 1 + c_idx
                            efts.append((action_idx, cloud_eft))

                    # Select action with minimum EFT
                    best_action = min(efts, key=lambda x: x[1])[0]
                    if best_action >= n_actions:
                        best_action = 0
                    
                    # Apply DAG mask if enabled
                    avail_actions = getattr(agent, 'avail_action', None)
                    if avail_actions is not None:
                        # mask out efts
                        valid_efts = [x for x in efts if x[0] < len(avail_actions) and avail_actions[x[0]] == 1]
                        if valid_efts:
                            best_action = min(valid_efts, key=lambda x: x[1])[0]
                        else:
                            best_action = world._least_violating_fallback_action(agent)

                    chosen_action = best_action
                
                actions[i, agent_id, 0] = chosen_action
                action_one_hot = np.zeros(n_actions)
                action_one_hot[chosen_action] = 1
                one_hot_action_env.append(action_one_hot)
            actions_env.append(one_hot_action_env)

        return values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env

    def collect_greedy_cloud(self, step):
        values = np.zeros((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        actions = np.zeros((self.n_rollout_threads, self.num_agents, 1), dtype=np.int32)
        action_log_probs = np.zeros((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        rnn_states = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        rnn_states_critic = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)

        # Server fixed positions (same as greedy)
        servers_pos = np.array([
            [250, 250],
            [750, 250],
            [250, 750],
            [750, 750]
        ])

        actions_env = []
        for i in range(self.n_rollout_threads):
            one_hot_action_env = []
            world = getattr(self.envs.envs[i], 'world', None)
            
            for agent_id in range(self.num_agents):
                n_actions = self.envs.action_space[agent_id].n
                
                if world is None:
                    chosen_action = 0  # Fallback
                else:
                    agent = world.agents[agent_id]
                    subtask, wf = world._current_agent_subtasks.get(agent.id, (None, None))
                    
                    # Computation intensive if compute_workload > 1e6 cycles
                    is_comp = (subtask.compute_workload > 1e6) if subtask else False
                    
                    if is_comp and hasattr(world, 'clouds') and len(world.clouds) > 0:
                        # Offload to cloud (assuming index is after all edge servers)
                        c_idx = 0
                        chosen_action = len(world.servers) + 1 + c_idx
                        if chosen_action >= n_actions:
                            chosen_action = n_actions - 1  # Cap to max action if index out of bounds
                    else:
                        # Greedily choose nearest edge server
                        obs = self.buffer[agent_id].obs[step][i]
                        pos_x = obs[-4] * 1000.0
                        pos_y = obs[-3] * 1000.0
                        agent_pos = np.array([pos_x, pos_y])

                        dists = np.linalg.norm(servers_pos - agent_pos, axis=1)
                        closest_server_idx = np.argmin(dists)
                        chosen_action = closest_server_idx + 1

                    # Apply DAG mask if enabled to ensure valid actions
                    avail_actions = getattr(agent, 'avail_action', None)
                    if avail_actions is not None:
                        if chosen_action < len(avail_actions) and avail_actions[chosen_action] == 0:
                            chosen_action = world._least_violating_fallback_action(agent)
                
                actions[i, agent_id, 0] = chosen_action
                action_one_hot = np.zeros(n_actions)
                action_one_hot[chosen_action] = 1
                one_hot_action_env.append(action_one_hot)

            actions_env.append(one_hot_action_env)

        return values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env

    def insert(self, data):
        # obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic = data
        obs, share_obs, rewards, dones, infos, available_actions, \
            values, actions, action_log_probs, rnn_states, rnn_states_critic = data

        rnn_states, rnn_states_critic, masks = apply_gru_hidden_state_lifecycle(
            rnn_states, rnn_states_critic, dones, self.recurrent_N, self.hidden_size
        )

        dones_env = np.all(dones, axis=1)
        share_obs = []
        for o in obs:
            share_obs.append(list(chain(*o)))
        share_obs = np.array(share_obs)

        for agent_id in range(self.num_agents):
            if not self.use_centralized_V:
                share_obs = np.array(list(obs[:, agent_id]))

            # P1 decision mask: 1 if this agent made a first placement this step
            dm = np.zeros((self.n_rollout_threads, 1), dtype=np.float32)
            envs = getattr(self.envs, 'envs', None)
            if envs is not None:
                for ti, env in enumerate(envs):
                    world = getattr(env, 'world', None)
                    if world is None:
                        continue
                    ag = world.agents[agent_id]
                    if bool(getattr(ag, '_p1_placement_decision', False)):
                        dm[ti, 0] = 1.0
            self.buffer[agent_id].insert(share_obs,
                                         np.array(list(obs[:, agent_id])),
                                         rnn_states[:, agent_id],
                                         rnn_states_critic[:, agent_id],
                                         actions[:, agent_id],
                                         action_log_probs[:, agent_id],
                                         values[:, agent_id],
                                         rewards[:, agent_id],
                                         masks[:, agent_id],
                                         available_actions=available_actions[:, agent_id],
                                         decision_masks=dm)

    @torch.no_grad()
    def eval(self, total_num_steps):
        eval_episode_rewards = []
        eval_obs = self.eval_envs.reset()

        eval_rnn_states = np.zeros((self.n_eval_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

        for eval_step in range(self.episode_length):
            eval_temp_actions_env = []
            for agent_id in range(self.num_agents):
                self.trainer[agent_id].prep_rollout()
                eval_action, eval_rnn_state = self.trainer[agent_id].policy.act(np.array(list(eval_obs[:, agent_id])),
                                                                                eval_rnn_states[:, agent_id],
                                                                                eval_masks[:, agent_id],
                                                                                deterministic=True)

                eval_action = eval_action.detach().cpu().numpy()
                # rearrange action
                if self.eval_envs.action_space[agent_id].__class__.__name__ == 'MultiDiscrete':
                    for i in range(self.eval_envs.action_space[agent_id].shape):
                        eval_uc_action_env = np.eye(self.eval_envs.action_space[agent_id].high[i]+1)[eval_action[:, i]]
                        if i == 0:
                            eval_action_env = eval_uc_action_env
                        else:
                            eval_action_env = np.concatenate((eval_action_env, eval_uc_action_env), axis=1)
                elif self.eval_envs.action_space[agent_id].__class__.__name__ == 'Discrete':
                    eval_action_env = np.squeeze(np.eye(self.eval_envs.action_space[agent_id].n)[eval_action], 1)
                else:
                    raise NotImplementedError

                eval_temp_actions_env.append(eval_action_env)
                eval_rnn_states[:, agent_id] = _t2n(eval_rnn_state)
                
            # [envs, agents, dim]
            eval_actions_env = []
            for i in range(self.n_eval_rollout_threads):
                eval_one_hot_action_env = []
                for eval_temp_action_env in eval_temp_actions_env:
                    eval_one_hot_action_env.append(eval_temp_action_env[i])
                eval_actions_env.append(eval_one_hot_action_env)

            # Obser reward and next obs
            eval_obs, eval_rewards, eval_dones, eval_infos = self.eval_envs.step(eval_actions_env)
            eval_episode_rewards.append(eval_rewards)

            eval_rnn_states[eval_dones == True] = np.zeros(((eval_dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
            eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
            eval_masks[eval_dones == True] = np.zeros(((eval_dones == True).sum(), 1), dtype=np.float32)

        eval_episode_rewards = np.array(eval_episode_rewards)
        
        eval_train_infos = []
        for agent_id in range(self.num_agents):
            eval_average_episode_rewards = np.mean(np.sum(eval_episode_rewards[:, :, agent_id], axis=0))
            eval_train_infos.append({'eval_average_episode_rewards': eval_average_episode_rewards})
            print("eval average episode rewards of agent%i: " % agent_id + str(eval_average_episode_rewards))

        self.log_train(eval_train_infos, total_num_steps)  

    @torch.no_grad()
    def render(self):        
        all_frames = []
        for episode in range(self.all_args.render_episodes):
            episode_rewards = []
            obs = self.envs.reset()
            if self.all_args.save_gifs:
                image = self.envs.render('rgb_array')[0][0]
                all_frames.append(image)

            rnn_states = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
            masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)

            for step in range(self.episode_length):
                calc_start = time.time()
                
                temp_actions_env = []
                for agent_id in range(self.num_agents):
                    if not self.use_centralized_V:
                        share_obs = np.array(list(obs[:, agent_id]))
                    self.trainer[agent_id].prep_rollout()
                    action, rnn_state = self.trainer[agent_id].policy.act(np.array(list(obs[:, agent_id])),
                                                                        rnn_states[:, agent_id],
                                                                        masks[:, agent_id],
                                                                        deterministic=True)

                    action = action.detach().cpu().numpy()
                    # rearrange action
                    if self.envs.action_space[agent_id].__class__.__name__ == 'MultiDiscrete':
                        for i in range(self.envs.action_space[agent_id].shape):
                            uc_action_env = np.eye(self.envs.action_space[agent_id].high[i]+1)[action[:, i]]
                            if i == 0:
                                action_env = uc_action_env
                            else:
                                action_env = np.concatenate((action_env, uc_action_env), axis=1)
                    elif self.envs.action_space[agent_id].__class__.__name__ == 'Discrete':
                        action_env = np.squeeze(np.eye(self.envs.action_space[agent_id].n)[action], 1)
                    else:
                        raise NotImplementedError

                    temp_actions_env.append(action_env)
                    rnn_states[:, agent_id] = _t2n(rnn_state)
                   
                # [envs, agents, dim]
                actions_env = []
                for i in range(self.n_rollout_threads):
                    one_hot_action_env = []
                    for temp_action_env in temp_actions_env:
                        one_hot_action_env.append(temp_action_env[i])
                    actions_env.append(one_hot_action_env)

                # Obser reward and next obs
                obs, rewards, dones, infos = self.envs.step(actions_env)
                episode_rewards.append(rewards)

                rnn_states[dones == True] = np.zeros(((dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
                masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
                masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)

                if self.all_args.save_gifs:
                    image = self.envs.render('rgb_array')[0][0]
                    all_frames.append(image)
                    calc_end = time.time()
                    elapsed = calc_end - calc_start
                    if elapsed < self.all_args.ifi:
                        time.sleep(self.all_args.ifi - elapsed)

            episode_rewards = np.array(episode_rewards)
            for agent_id in range(self.num_agents):
                average_episode_rewards = np.mean(np.sum(episode_rewards[:, :, agent_id], axis=0))
                print("eval average episode rewards of agent%i: " % agent_id + str(average_episode_rewards))
        
        if self.all_args.save_gifs:
            imageio.mimsave(str(self.gif_dir) + '/render.gif', all_frames, duration=self.all_args.ifi)

    def save(self):
        super(MECRunner, self).save()
        if hasattr(self, 'meta_controller') and self.meta_controller is not None:
            torch.save(self.meta_controller.network.state_dict(), str(self.save_dir) + "/meta_controller.pt")

    def restore(self):
        super(MECRunner, self).restore()
        if hasattr(self, 'meta_controller') and self.meta_controller is not None:
            meta_path = str(self.model_dir) + '/meta_controller.pt'
            if os.path.exists(meta_path):
                self.meta_controller.network.load_state_dict(torch.load(meta_path, map_location=str(self.device)))
                print(f"Successfully loaded Meta-Controller weights from {meta_path}")
            else:
                print(f"Meta-Controller weights not found at {meta_path}. Using initialized/rule-based weights.")
