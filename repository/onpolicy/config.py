import argparse


def get_config():
    """
    The configuration parser for common hyperparameters of all environment. 
    Please reach each `scripts/train/<env>_runner.py` file to find private hyperparameters
    only used in <env>.

    Prepare parameters:
        --algorithm_name <algorithm_name>
            specifiy the algorithm, including `["rmappo", "mappo", "rmappg", "mappg", "trpo"]`
        --experiment_name <str>
            an identifier to distinguish different experiment.
        --seed <int>
            set seed for numpy and torch 
        --cuda
            by default True, will use GPU to train; or else will use CPU; 
        --cuda_deterministic
            by default, make sure random seed effective. if set, bypass such function.
        --n_training_threads <int>
            number of training threads working in parallel. by default 1
        --n_rollout_threads <int>
            number of parallel envs for training rollout. by default 32
        --n_eval_rollout_threads <int>
            number of parallel envs for evaluating rollout. by default 1
        --n_render_rollout_threads <int>
            number of parallel envs for rendering, could only be set as 1 for some environments.
        --num_env_steps <int>
            number of env steps to train (default: 10e6)
        --user_name <str>
            [for wandb usage], to specify user's name for simply collecting training data.
        --use_wandb
            [for wandb usage], by default True, will log date to wandb server. or else will use tensorboard to log data.
    
    Env parameters:
        --env_name <str>
            specify the name of environment
        --use_obs_instead_of_state
            [only for some env] by default False, will use global state; or else will use concatenated local obs.
    
    Replay Buffer parameters:
        --episode_length <int>
            the max length of episode in the buffer. 
    
    Network parameters:
        --share_policy
            by default True, all agents will share the same network; set to make training agents use different policies. 
        --use_centralized_V
            by default True, use centralized training mode; or else will decentralized training mode.
        --stacked_frames <int>
            Number of input frames which should be stack together.
        --hidden_size <int>
            Dimension of hidden layers for actor/critic networks
        --layer_N <int>
            Number of layers for actor/critic networks
        --use_ReLU
            by default True, will use ReLU. or else will use Tanh.
        --use_popart
            by default True, use PopArt to normalize rewards. 
        --use_valuenorm
            by default True, use running mean and std to normalize rewards. 
        --use_feature_normalization
            by default True, apply layernorm to normalize inputs. 
        --use_orthogonal
            by default True, use Orthogonal initialization for weights and 0 initialization for biases. or else, will use xavier uniform inilialization.
        --gain
            by default 0.01, use the gain # of last action layer
        --use_naive_recurrent_policy
            by default False, use the whole trajectory to calculate hidden states.
        --use_recurrent_policy
            by default, use Recurrent Policy. If set, do not use.
        --recurrent_N <int>
            The number of recurrent layers ( default 1).
        --data_chunk_length <int>
            Time length of chunks used to train a recurrent_policy, default 10.
    
    Optimizer parameters:
        --lr <float>
            learning rate parameter,  (default: 5e-4, fixed).
        --critic_lr <float>
            learning rate of critic  (default: 5e-4, fixed)
        --opti_eps <float>
            RMSprop optimizer epsilon (default: 1e-5)
        --weight_decay <float>
            coefficience of weight decay (default: 0)
    
    PPO parameters:
        --ppo_epoch <int>
            number of ppo epochs (default: 15)
        --use_clipped_value_loss 
            by default, clip loss value. If set, do not clip loss value.
        --clip_param <float>
            ppo clip parameter (default: 0.2)
        --num_mini_batch <int>
            number of batches for ppo (default: 1)
        --entropy_coef <float>
            entropy term coefficient (default: 0.01)
        --use_max_grad_norm 
            by default, use max norm of gradients. If set, do not use.
        --max_grad_norm <float>
            max norm of gradients (default: 0.5)
        --use_gae
            by default, use generalized advantage estimation. If set, do not use gae.
        --gamma <float>
            discount factor for rewards (default: 0.99)
        --gae_lambda <float>
            gae lambda parameter (default: 0.95)
        --use_proper_time_limits
            by default, the return value does consider limits of time. If set, compute returns with considering time limits factor.
        --use_huber_loss
            by default, use huber loss. If set, do not use huber loss.
        --use_value_active_masks
            by default True, whether to mask useless data in value loss.  
        --huber_delta <float>
            coefficient of huber loss.  
    
    PPG parameters:
        --aux_epoch <int>
            number of auxiliary epochs. (default: 4)
        --clone_coef <float>
            clone term coefficient (default: 0.01)
    
    Run parameters锛?        --use_linear_lr_decay
            by default, do not apply linear decay to learning rate. If set, use a linear schedule on the learning rate
    
    Save & Log parameters:
        --save_interval <int>
            time duration between contiunous twice models saving.
        --log_interval <int>
            time duration between contiunous twice log printing.
    
    Eval parameters:
        --use_eval
            by default, do not start evaluation. If set`, start evaluation alongside with training.
        --eval_interval <int>
            time duration between contiunous twice evaluation progress.
        --eval_episodes <int>
            number of episodes of a single evaluation.
    
    Render parameters:
        --save_gifs
            by default, do not save render video. If set, save video.
        --use_render
            by default, do not render the env during training. If set, start render. Note: something, the environment has internal render process which is not controlled by this hyperparam.
        --render_episodes <int>
            the number of episodes to render a given env
        --ifi <float>
            the play interval of each rendered image in saved video.
    
    Pretrained parameters:
        --model_dir <str>
            by default None. set the path to pretrained model.
    """
    parser = argparse.ArgumentParser(
        description='onpolicy', formatter_class=argparse.RawDescriptionHelpFormatter)

    # prepare parameters
    parser.add_argument("--algorithm_name", type=str,
                        default='mappo', choices=["rmappo", "mappo", "ippo", "maddpg", "local", "random", "greedy", "heft", "greedy-cloud"], help="Which algorithm to run. mappo, rmappo, ippo, maddpg, local, random, greedy, heft, greedy-cloud")
    parser.add_argument("--use_attention", action='store_true', default=True,
                        help="Whether to use cross-agent attention in the Critic")
    parser.add_argument("--no_attention", dest='use_attention', action='store_false',
                        help="Disable cross-agent Critic attention for component ablation")

    parser.add_argument("--experiment_name", type=str, default="check", help="an identifier to distinguish different experiment.")
    # 瀹為獙鐨勬椂鍊欐敼seed
    parser.add_argument("--seed", type=int, default=1, help="Random seed for numpy/torch")
    
    parser.add_argument("--cuda", action='store_false', default=True, help="by default True, will use GPU to train; or else will use CPU;")
    parser.add_argument("--cuda_deterministic",
                        action='store_false', default=True, help="by default, make sure random seed effective. if set, bypass such function.")
    parser.add_argument("--n_training_threads", type=int,
                        default=4, help="Number of torch threads for training")
    parser.add_argument("--n_rollout_threads", type=int, default=1,
                        help="Number of parallel envs for training rollouts")
    parser.add_argument("--n_eval_rollout_threads", type=int, default=1,
                        help="Number of parallel envs for evaluating rollouts")
    parser.add_argument("--n_render_rollout_threads", type=int, default=1,
                        help="Number of parallel envs for rendering rollouts")
    parser.add_argument("--num_env_steps", type=int, default=8e3,
                        help='Number of environment steps to train (default: 10e6)')
    parser.add_argument("--user_name", type=str, default='shuoyuan-gao0201', help="[for wandb usage], to specify user's name for simply collecting training data.")
    parser.add_argument("--use_wandb", action='store_true', default=False, help="[for wandb usage], disabled by default. Pass this flag to log to W&B using credentials configured outside the code.")

    # env parameters
    parser.add_argument("--env_name", type=str, default='MEC', help="specify the name of environment")
    parser.add_argument("--use_obs_instead_of_state", action='store_true',
                        default=False, help="Whether to use global state or concatenated obs")

    # replay buffer parameters
    parser.add_argument("--episode_length", type=int,
                        default=200, help="Max length for any episode")

    # network parameters
    parser.add_argument("--share_policy", action='store_false',
                        default=False, help='Whether agent share the same policy')
    parser.add_argument("--use_centralized_V", action='store_false',
                        default=True, help="Whether to use centralized V function")
    parser.add_argument("--stacked_frames", type=int, default=1,
                        help="Dimension of hidden layers for actor/critic networks")
    parser.add_argument("--use_stacked_frames", action='store_true',
                        default=False, help="Whether to use stacked_frames")
    parser.add_argument("--hidden_size", type=int, default=64,
                        help="Dimension of hidden layers for actor/critic networks") 
    parser.add_argument("--layer_N", type=int, default=1,
                        help="Number of layers for actor/critic networks")
    parser.add_argument("--use_ReLU", action='store_false',
                        default=True, help="Whether to use ReLU")
    parser.add_argument("--use_popart", action='store_true', default=False, help="by default False, use PopArt to normalize rewards.")
    parser.add_argument("--use_valuenorm", action='store_false', default=True, help="by default True, use running mean and std to normalize rewards.")
    parser.add_argument("--use_feature_normalization", action='store_false',
                        default=True, help="Whether to apply layernorm to the inputs")
    parser.add_argument("--use_orthogonal", action='store_false', default=True,
                        help="Whether to use Orthogonal initialization for weights and 0 initialization for biases")
    parser.add_argument("--gain", type=float, default=0.01,
                        help="The gain # of last action layer")

    # recurrent parameters
    parser.add_argument("--use_naive_recurrent_policy", action='store_true',
                        default=False, help='Whether to use a naive recurrent policy')
    # recurrent temporal encoder (implemented by RNNLayer/GRU)
    parser.add_argument("--use_recurrent_policy", action='store_false',
                        default=True, help='use a recurrent policy')
    parser.add_argument("--no_temporal_encoder", action='store_true',
                        default=False,
                        help="Disable the recurrent temporal encoder for module-level ablation.")
    parser.add_argument("--recurrent_N", type=int, default=1, help="The number of recurrent layers.")
    parser.add_argument("--data_chunk_length", type=int, default=10,
                        help="Time length of chunks used to train a recurrent_policy")

    # optimizer parameters
    parser.add_argument("--lr", type=float, default=5e-4,
                        help='learning rate (default: 5e-4)')
    parser.add_argument("--critic_lr", type=float, default=5e-4,
                        help='critic learning rate (default: 5e-4)')
    parser.add_argument("--opti_eps", type=float, default=1e-5,
                        help='RMSprop optimizer epsilon (default: 1e-5)')
    parser.add_argument("--weight_decay", type=float, default=0)

    # trpo parameters
    parser.add_argument("--kl_threshold", type=float, 
                        default=0.01, help='the threshold of kl-divergence (default: 0.01)')
    parser.add_argument("--ls_step", type=int, 
                        default=10, help='number of line search (default: 10)')
    parser.add_argument("--accept_ratio", type=float, 
                        default=0.5, help='accept ratio of loss improve (default: 0.5)')

    # ppo parameters
    parser.add_argument("--ppo_epoch", type=int, default=15,
                        help='number of ppo epochs (default: 15)')
    parser.add_argument("--use_clipped_value_loss",
                        action='store_false', default=True, help="by default, clip loss value. If set, do not clip loss value.")
    parser.add_argument("--clip_param", type=float, default=0.2,
                        help='ppo clip parameter (default: 0.2)')
    parser.add_argument("--num_mini_batch", type=int, default=1,
                        help='number of batches for ppo (default: 1)')
    parser.add_argument("--entropy_coef", type=float, default=0.01,
                        help='entropy term coefficient (default: 0.01)')
    parser.add_argument("--value_loss_coef", type=float,
                        default=1, help='value loss coefficient (default: 0.5)')
    parser.add_argument("--use_max_grad_norm",
                        action='store_false', default=True, help="by default, use max norm of gradients. If set, do not use.")
    parser.add_argument("--max_grad_norm", type=float, default=10.0,
                        help='max norm of gradients (default: 0.5)')
    parser.add_argument("--use_gae", action='store_false',
                        default=True, help='use generalized advantage estimation')
    parser.add_argument("--gamma", type=float, default=0.99,
                        help='discount factor for rewards (default: 0.99)')
    parser.add_argument("--gae_lambda", type=float, default=0.95,
                        help='gae lambda parameter (default: 0.95)')
    parser.add_argument("--use_proper_time_limits", action='store_true',
                        default=False, help='compute returns taking into account time limits')
    parser.add_argument("--use_huber_loss", action='store_false', default=True, help="by default, use huber loss. If set, do not use huber loss.")
    parser.add_argument("--use_value_active_masks",
                        action='store_false', default=True, help="by default True, whether to mask useless data in value loss.")
    parser.add_argument("--use_policy_active_masks",
                        action='store_false', default=True, help="by default True, whether to mask useless data in policy loss.")
    parser.add_argument("--huber_delta", type=float, default=10.0, help=" coefficience of huber loss.")

    # run parameters
    parser.add_argument("--use_linear_lr_decay", action='store_true',
                        default=False, help='use a linear schedule on the learning rate')
    # save parameters
    parser.add_argument("--save_interval", type=int, default=1, help="time duration between contiunous twice models saving.")

    # log parameters
    parser.add_argument("--log_interval", type=int, default=1, help="time duration between contiunous twice log printing.")

    # eval parameters
    parser.add_argument("--use_eval", action='store_true', default=False, help="by default, do not start evaluation. If set`, start evaluation alongside with training.")
    parser.add_argument("--eval_interval", type=int, default=25, help="time duration between contiunous twice evaluation progress.")
    parser.add_argument("--eval_episodes", type=int, default=32, help="number of episodes of a single evaluation.")

    # render parameters
    parser.add_argument("--save_gifs", action='store_true', default=False, help="by default, do not save render video. If set, save video.")
    parser.add_argument("--use_render", action='store_true', default=False, help="by default, do not render the env during training. If set, start render. Note: something, the environment has internal render process which is not controlled by this hyperparam.")
    parser.add_argument("--render_episodes", type=int, default=5, help="the number of episodes to render a given env")
    parser.add_argument("--ifi", type=float, default=0.1, help="the play interval of each rendered image in saved video.")

    # pretrained parameters
    parser.add_argument("--model_dir", type=str, default=None, help="by default None. set the path to pretrained model.")
    
    # add for transformer
    parser.add_argument("--encode_state", action='store_true', default=False)
    parser.add_argument("--n_block", type=int, default=1)
    parser.add_argument("--n_embd", type=int, default=64)
    parser.add_argument("--n_head", type=int, default=1)
    parser.add_argument("--dec_actor", action='store_true', default=False)
    parser.add_argument("--share_actor", action='store_true', default=False)

    # add for online multi-task
    parser.add_argument("--train_maps", type=str, nargs='+', default=None)
    parser.add_argument("--eval_maps", type=str, nargs='+', default=None)

    # --- AMLAS-HD: DAG workflow & cloud parameters ---
    parser.add_argument("--use_dag", action='store_true', default=False,
                        help="Enable DAG workflow scheduling mode")
    parser.add_argument("--dag_type", type=str, default='general',
                        choices=['pipeline', 'fork_join', 'tree', 'general'],
                        help="DAG topology type for workflow generation")
    parser.add_argument("--dag_num_tasks", type=int, default=8,
                        help="Number of sub-tasks per DAG workflow")
    parser.add_argument("--dag_ratio", type=float, default=0.3,
                        help="Ratio of DAG workflows vs atomic tasks")
    parser.add_argument("--num_servers", type=int, default=4,
                        help="Number of edge MEC servers for scalability experiments.")
    parser.add_argument("--max_servers", type=int, default=0,
                        help="Opt-in M-agnostic interface: pad the edge dimension of the "
                             "observation/action/mask to this width so one policy can be "
                             "trained and evaluated across smaller num_servers values. "
                             "0 disables padding (legacy bit-identical).")
    parser.add_argument("--num_clouds", type=int, default=1,
                        help="Number of cloud servers")
    parser.add_argument("--cloud_freq", type=float, default=50.0,
                        help="Cloud server frequency in GHz")
    parser.add_argument("--cloud_latency", type=float, default=0.03,
                        help="Cloud server one-way backhaul latency in seconds")
    parser.add_argument("--cloud_batch_size", type=int, default=64,
                        help="Cloud processing batch size")
    parser.add_argument("--cloud_max_wait", type=int, default=2,
                        help="Cloud maximum wait slots")
    parser.add_argument("--gnn_hidden_dim", type=int, default=64,
                        help="Hidden dimension for GNN DAG encoder")
    parser.add_argument("--gnn_num_heads", type=int, default=4,
                        help="Number of attention heads for GAT encoder")
    parser.add_argument("--gnn_num_layers", type=int, default=2,
                        help="Number of GAT layers in DAG encoder (default: 2)")

    # --- Ablation switches ---
    parser.add_argument("--use_gnn_fusion", action='store_true', default=True,
                        help="Use GNN DAG encoder + gated fusion in Actor (AMLAS-HD). "
                             "Set --no_gnn_fusion to disable for ablation.")
    parser.add_argument("--no_gnn_fusion", dest='use_gnn_fusion', action='store_false',
                        help="Disable GNN fusion (ablation: AMLAS-HD w/o GNN)")
    parser.add_argument("--use_dag_mask", action='store_true', default=True,
                        help="Use DAG-aware action masking (AMLAS-HD). "
                             "Set --no_dag_mask to disable for ablation.")
    parser.add_argument("--no_dag_mask", dest='use_dag_mask', action='store_false',
                        help="Disable DAG-aware action masking (ablation: AMLAS-HD w/o DAG mask)")
    parser.add_argument("--dag_mask_deadline_gate", action='store_true', default=False,
                        help="If set with --use_dag_mask: only hard-block actions whose projected "
                             "EFT exceeds the deadline (mask audit 2026-10-27). Default off preserves legacy hard mask.")
    parser.add_argument("--dag_mask_mode", type=str, default="hard",
                        choices=["hard", "soft", "off"],
                        help="DAG constraint mode for H-DAS. hard=legacy zeros (default); "
                             "soft=no hard zeros, feed constraint features as learnable logit bias; "
                             "off=no DAG mask/soft features. --no_dag_mask forces off.")
    parser.add_argument("--soft_dag_scale", type=float, default=1.0,
                        help="Scale for soft DAG logit offsets when --dag_mask_mode soft")
    parser.add_argument("--use_reward_shaping", action='store_true', default=False,
                        help="Enable three-layer reward shaping")
    parser.add_argument("--no_reward_shaping", dest='use_reward_shaping', action='store_false',
                        help="Disable three-layer reward shaping")

    # --- AMLAS-HD: Meta-Controller (L3) parameters ---
    parser.add_argument("--use_meta_controller", action='store_true', default=False,
                        help="Enable Meta-Controller (L3 system-level decision layer)")
    parser.add_argument("--no_meta_controller", dest="use_meta_controller", action="store_false",
                        help="Disable meta controller explicitly")
    parser.add_argument("--meta_lr", type=float, default=5e-5,
                        help="Meta-Controller learning rate (slow timescale, 1/10 of L1)")
    parser.add_argument("--meta_update_interval", type=int, default=10,
                        help="Meta-Controller update interval (time slots)")
    parser.add_argument("--meta_q_th_high", type=float, default=0.8,
                        help="Rule-assisted policy: high load threshold")
    parser.add_argument("--meta_q_th_low", type=float, default=0.3,
                        help="Rule-assisted policy: low load threshold")
    parser.add_argument("--use_policy_modulation", action='store_true', default=True,
                        help="Enable alpha_cloud policy modulation in Actor")
    parser.add_argument("--no_policy_modulation", dest='use_policy_modulation', action='store_false',
                        help="Disable policy modulation (ablation)")

    # --- Ablation: Hierarchical Critic (搂4.4.3) ---
    parser.add_argument("--use_hierarchical_critic", action='store_true', default=True,
                        help="Use Hierarchical Critic (Global+Regional) instead of standard R_Critic")
    parser.add_argument("--no_hierarchical_critic", dest='use_hierarchical_critic', action='store_false',
                        help="Disable Hierarchical Critic (ablation: use standard R_Critic)")
    parser.add_argument("--lambda_global", type=float, default=0.7,
                        help="Global Critic weight for Hierarchical Critic")
    parser.add_argument("--lambda_regional", type=float, default=0.3,
                        help="Regional Critic weight for Hierarchical Critic")
    # --- H-DAS revision 2026-10-23 (R1-2, R1-4, R1-1 round 1) ---
    parser.add_argument("--regional_cap", type=int, default=0,
                        help="Max IMR observations per GRC regional head; 0 = N (no truncation, every IMR is represented); -1 = legacy floor(N/M).")
    parser.add_argument("--legacy_region_grouping", action='store_true', default=False,
                        help="Reproduce the pre-revision (inconsistent) GRC grouping for provenance checks only.")
    # --- Revision 20261024: opt-in edge-cloud realism (defaults reproduce legacy behaviour) ---
    parser.add_argument("--cloud_max_concurrency", type=int, default=0,
                        help="Cloud aggregate capacity = K * cloud_freq shared among active tasks "
                             "(per-task cap cloud_freq). 0 = unlimited parallelism (legacy).")
    parser.add_argument("--cloud_backhaul_mbps", type=float, default=0.0,
                        help="Shared edge->cloud backhaul bandwidth in Mbit/s; uploads (input + "
                             "off-cloud dependency data) are serialized FIFO on the link. 0 = off (legacy).")
    parser.add_argument("--cdc_count_cloud_transfer", action='store_true', default=False,
                        help="Evaluation CDC also counts input data moved over the edge-cloud link.")
    parser.add_argument("--cloud_cost_weight", type=float, default=0.0,
                        help="Per-submission reward penalty for cloud usage (learned methods only).")
    parser.add_argument("--deadline_slack", type=float, default=5.0,
                        help="DAG deadline scale rho_D (deadline = critical path * slack, clipped to 1-10 s); paper 5.")
    parser.add_argument("--workflow_trace_dir", type=str, default="",
                        help="If set, eval loads frozen exogenous workflow JSON traces (test_seed_<N>.json) instead of live DAGGenerator/arrival RNG. Independent of training seed. Empty = legacy behaviour.")
    parser.add_argument("--fix_edge_queue", action='store_true', default=False,
                        help="Edge servers serve one slot per env step (legacy drains the whole queue each step in "
                             "virtual time, so queues always read empty and backlog never carries over).")
    parser.add_argument("--obs_remaining_deadline", action='store_true', default=False,
                        help="P2: replace obs slot 2 (clip(delay_tol/2,0,1), saturated) with remaining time to the bound "
                             "workflow's absolute deadline at decision: clip((create_time+deadline-now)/D_max,0,1), "
                             "D_max = DAGGenerator.deadline_range[1] (training config, 10 s). Overdue -> 0. "
                             "No bound DAG subtask -> 0. Same obs dimension.")
    parser.add_argument("--rich_obs", action='store_true', default=False,
                        help="Append HEFT-style features to agent obs: projected finish time of the current subtask on "
                             "local / each edge / cloud (t/(1+t), s), edge queue waits, backhaul backlog. Off = legacy obs.")
    parser.add_argument("--fix_cloud_load_obs", action='store_true', default=False,
                        help="Use real cloud congestion (active+buffered tasks / capacity, backhaul backlog) "
                             "in obs cloud_load, meta-controller Q_cloud and reward utilization. Off = legacy (always 0).")
    parser.add_argument("--assign_before_decision", action='store_true', default=False,
                        help="Assign ready DAG subtasks at the end of the previous step so the "
                             "decision-time observation shows the subtask the action will place.")
    parser.add_argument("--cloud_requires_edge_uplink", action='store_true', default=False,
                        help="Mask cloud execution when no reachable non-faulted edge uplink exists.")
    parser.add_argument("--no_gat_edge_features", dest='use_gat_edge_features', action='store_false', default=True,
                        help="Disable data-volume edge features in DAG GAT attention (old checkpoints).")
    parser.add_argument("--eft_prior", type=str, default="off", choices=["off", "learned"],
                        help="learned: add beta*(-z(EFT_a)) to actor logits; EFT from the HEFT estimator; beta=softplus(head(alpha, cloud load, crit))")
    parser.add_argument("--eft_beta_init", type=float, default=1.0, help="initial beta for --eft_prior learned")
    parser.add_argument("--modulation_mode", type=str, default="legacy", choices=["legacy", "learned"],
                        help="policy modulation: legacy hardcoded offsets, or learned bounded per-action offsets")
    parser.add_argument("--modulation_scale", type=float, default=1.0, help="bound for learned modulation offsets (tanh*scale)")
    parser.add_argument("--comp_threshold_mode", type=str, default="legacy",
                        choices=["legacy", "relative_eft", "median"],
                        help="I_comp for policy modulation: legacy = workload>1e6 cycles (always true for 0.5-5e9 DAGs); "
                             "relative_eft = projected local completion / projected cloud completion > comp_ratio; "
                             "median = workload above the current DAG's median workload")
    parser.add_argument("--comp_ratio", type=float, default=1.0,
                        help="ratio threshold for --comp_threshold_mode relative_eft")
    parser.add_argument("--fixed_alpha_cloud", type=float, default=None,
                        help="Fix alpha_cloud to a specific value (e.g. 0.5) when Meta-Controller is off")

    # --- Reward Weight Sensitivity (搂5.4) ---
    parser.add_argument("--omega_1", type=float, default=1.0,
                        help="Local utility (r_task) weight for unified reward (AMLAS: individual delay/energy)")
    parser.add_argument("--omega_2", type=float, default=1.0,
                        help="Global utility (r_system) weight for unified reward (AMLAS: throughput/utilization)")
    parser.add_argument("--gamma_wf", type=float, default=0.5,
                        help="Workflow-level reward discount factor (AMLAS-HD)")
    parser.add_argument("--gamma_sys", type=float, default=0.3,
                        help="System-level reward discount factor (AMLAS-HD)")


    # --- C0-R1 diagnostic training protocol (opt-in; default off) ---
    parser.add_argument("--c0_r1_protocol", action="store_true", default=False,
                        help="Enable C0-R1: stop arrivals at horizon, drain to deadlines, WSR diagnostic reward, gamma=1.")
    parser.add_argument("--p1_actor_decision_mask", action="store_true", default=False,
                        help="P1: compute actor/entropy loss only on first DAG placement decisions; critic/rewards unchanged.")
    parser.add_argument("--c0_r1_save_every_slots", type=int, default=4000,
                        help="Snapshot models every N env slots under C0-R1 (0 disables periodic snaps).")
    parser.add_argument("--c0_r1_arrival_horizon", type=int, default=200,
                        help="Slot after which new workflow arrivals stop under --c0_r1_protocol.")
    parser.add_argument("--c0_r1_wsr_reward", action="store_true", default=True,
                        help="Under --c0_r1_protocol, use 1/N on-time success team reward (broadcast).")
    parser.add_argument("--no_c0_r1_wsr_reward", dest="c0_r1_wsr_reward", action="store_false")

    # --- P5 path A: per-episode train scenario mix (opt-in; default off) ---
    parser.add_argument("--train_scenario_mix", action="store_true", default=False,
                        help="P5: each train episode sample C0/slack3/ratio20/stress with probs 0.25; only slack/tasks/ratio change.")
    parser.add_argument("--train_scenario_balanced", action="store_true", default=False,
                        help="With train_scenario_mix: independently shuffle all four scenarios per four training episodes.")
    parser.add_argument("--train_grid_mix", action="store_true", default=False,
                        help="Exploratory grid: each train episode samples one of four "
                             "(dag_num_tasks, num_servers) cells at fixed C0 slack/ratio; "
                             "requires --max_servers >= max cell M.")
    parser.add_argument("--train_grid_balanced", action="store_true", default=False,
                        help="With train_grid_mix: independently shuffle the four grid cells "
                             "per four training episodes (exact exposure balance).")
    parser.add_argument("--heft_residual", action="store_true", default=False,
                        help="P11: per-placement residual head on decision-time EFT/comm/queue/rem_deadline; zero-init last layer.")
    parser.add_argument("--eft_fixed_prior", action="store_true", default=False,
                        help="P12/P13 combined architecture: s(a)=-lambda*EFT(a)+delta_theta(a) then legal mask; "
                             "raw EFT seconds, lambda from --eft_fixed_prior_scale (default 1.0 = P12), "
                             "lowest-index ties, rule fallback. "
                             "Removes legacy cloud/edge bias outside the prior; H-DAS modules feed a "
                             "zero-init correction. Off = original P11/legacy path remains reproducible.")
    parser.add_argument("--eft_fixed_prior_scale", type=float, default=1.0,
                        help="P13: fixed positive scalar lambda multiplying only the EFT prior. "
                             "Not learned. Default 1.0 preserves P12. Ignored unless --eft_fixed_prior.")
    parser.add_argument("--eft_kl_beta", type=float, default=0.0,
                        help="P14: coefficient of the training-time term beta*KL(pi_EFT || pi_theta). "
                             "0 disables the term (P13 path). Frozen after calibration on training-"
                             "generator data; not chosen from development or blind WSR. "
                             "Requires --eft_fixed_prior. No extra rule at inference.")

    return parser

