"""Tabular Q-learning using only sampled transitions from reset() and step()."""

import torch


class QLearning:
    def __init__(self, mdp, seed=0):
        self.mdp = mdp
        self.discount = mdp.discount
        self.nStates = mdp.nStates
        self.nActions = mdp.nActions
        self.device = mdp.device

        self.generator = torch.Generator(device=self.device).manual_seed(seed)

    def epsilonGreedy(self, Q, state, epsilon):
        """Choose a uniform random action with probability epsilon, else act greedily.

        Draw the exploration coin even at epsilon zero to preserve the seeded
        sequence. The first action (UP) wins greedy ties.
        """

        u = torch.rand(1, generator=self.generator, device=self.device)
        if u.item() < epsilon:
            return torch.randint(
                self.nActions, (1,), generator=self.generator, device=self.device
            ).item()
        return torch.argmax(Q[state]).item()

    def qLearningUpdate(self, Q, state, action, reward, next_state, done, alpha):
        """Update one entry in place. Goals and timeouts both end bootstrapping."""

        target = reward
        if not done:
            target = reward + self.discount * torch.max(Q[next_state])
        Q[state, action] += alpha * (target - Q[state, action])
        return Q

    def qLearning(
        self,
        initialQ,
        num_episodes=1000,
        alpha=0.5,
        epsilon=0.1,
        *,
        on_episode=None,
    ):
        """Train on a copy of initialQ and return Q, greedy actions and episode returns.

        An optional observer receives the one-based episode and live table
        after each episode. Observers must treat the table as read-only.
        """

        Q = initialQ.clone()
        episode_rewards = []
        for episode in range(1, num_episodes + 1):
            state = self.mdp.reset()
            total_reward = 0.0
            done = False
            while not done:
                action = self.epsilonGreedy(Q, state, epsilon)
                next_state, reward, done = self.mdp.step(action)
                self.qLearningUpdate(Q, state, action, reward, next_state, done, alpha)
                total_reward += float(reward)
                state = next_state
            episode_rewards.append(total_reward)
            if on_episode is not None:
                on_episode(episode, Q)
        pi = torch.argmax(Q, dim=1)
        return Q, pi, episode_rewards
