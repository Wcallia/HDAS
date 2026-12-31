import torch
from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic import R_Actor, R_Critic, HierarchicalCritic
from onpolicy.utils.util import update_linear_schedule


class R_MAPPOPolicy:
    """
    MAPPO Policy  class. Wraps actor and critic networks to compute actions and value function predictions.

    :param args: (argparse.Namespace) arguments containing relevant model and policy information.
    :param obs_space: (gym.Space) observation space.
    :param cent_obs_space: (gym.Space) value function input space (centralized input for MAPPO, decentralized for IPPO).
    :param action_space: (gym.Space) action space.
    :param device: (torch.device) specifies the device to run on (cpu/gpu).
    """

    def __init__(self, args, obs_space, cent_obs_space, act_space, device=torch.device("cpu")):
        self.device = device
        self.lr = args.lr
        self.critic_lr = args.critic_lr
        self.opti_eps = args.opti_eps
        self.weight_decay = args.weight_decay

        self.obs_space = obs_space
        self.share_obs_space = cent_obs_space
        self.act_space = act_space

        self.actor = R_Actor(args, self.obs_space, self.act_space, self.device)
        if getattr(args, 'use_hierarchical_critic', True):
            # Using Hierarchical Critic (§4.4.3)
            # Find number of servers from world/config if possible, default to 4
            num_servers = getattr(args, 'num_servers', 4)  # Default servers according to paper
            self.critic = HierarchicalCritic(args, self.share_obs_space, self.obs_space, num_servers, self.device)
        else:
            self.critic = R_Critic(args, self.share_obs_space, self.obs_space, self.device)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),
                                                lr=self.lr, eps=self.opti_eps,
                                                weight_decay=self.weight_decay)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(),
                                                 lr=self.critic_lr,
                                                 eps=self.opti_eps,
                                                 weight_decay=self.weight_decay)

    def _critic_kwargs(self, kwargs):
        """Only the HierarchicalCritic consumes grouping inputs (R1-4)."""
        if not isinstance(self.critic, HierarchicalCritic):
            return {}
        return {k: kwargs[k] for k in ('agent_server_mapping', 'region_slots') if kwargs.get(k) is not None}

    def lr_decay(self, episode, episodes):
        """
        Decay the actor and critic learning rates.
        :param episode: (int) current training episode.
        :param episodes: (int) total number of training episodes.
        """
        update_linear_schedule(self.actor_optimizer, episode, episodes, self.lr)
        update_linear_schedule(self.critic_optimizer, episode, episodes, self.critic_lr)

    def get_actions(self, cent_obs, obs, rnn_states_actor, rnn_states_critic, masks, available_actions=None,
                    deterministic=False, **kwargs):
        """
        Compute actions and value function predictions for the given inputs.
        """
        actor_kwargs = {k: v for k, v in kwargs.items() if k not in ('agent_server_mapping', 'region_slots')}
        actions, action_log_probs, rnn_states_actor = self.actor(obs,
                                                                 rnn_states_actor,
                                                                 masks,
                                                                 available_actions,
                                                                 deterministic,
                                                                 **actor_kwargs)

        # Handle Hierarchical Critic optional agent_server_mapping if available in kwargs
        critic_kwargs = self._critic_kwargs(kwargs)

        values, rnn_states_critic = self.critic(cent_obs, rnn_states_critic, masks, **critic_kwargs)
        return values, actions, action_log_probs, rnn_states_actor, rnn_states_critic

    def get_values(self, cent_obs, rnn_states_critic, masks, **kwargs):
        """
        Get value function predictions.
        """
        critic_kwargs = self._critic_kwargs(kwargs)
        values, _ = self.critic(cent_obs, rnn_states_critic, masks, **critic_kwargs)
        return values

    def evaluate_actions(self, cent_obs, obs, rnn_states_actor, rnn_states_critic, action, masks,
                         available_actions=None, active_masks=None, **kwargs):
        """
        Get action logprobs / entropy and value function predictions for actor update.
        """
        actor_kwargs = {k: v for k, v in kwargs.items() if k not in ('agent_server_mapping', 'region_slots')}
        action_log_probs, dist_entropy = self.actor.evaluate_actions(obs,
                                                                     rnn_states_actor,
                                                                     action,
                                                                     masks,
                                                                     available_actions,
                                                                     active_masks,
                                                                     **actor_kwargs)

        critic_kwargs = self._critic_kwargs(kwargs)

        values, _ = self.critic(cent_obs, rnn_states_critic, masks, **critic_kwargs)
        return values, action_log_probs, dist_entropy

    def act(self, obs, rnn_states_actor, masks, available_actions=None, deterministic=False, **kwargs):
        """
        Compute actions using the given inputs.
        """
        actor_kwargs = {k: v for k, v in kwargs.items() if k not in ('agent_server_mapping', 'region_slots')}
        actions, _, rnn_states_actor = self.actor(obs, rnn_states_actor, masks, available_actions, deterministic, **actor_kwargs)
        return actions, rnn_states_actor
