"""Synchronous value iteration for discounted Markov decision processes."""

import torch


class ValueIteration:
    def __init__(self, mdp):
        self.R = mdp.R  # (nStates, nActions)
        self.P = mdp.P  # (nStates, nActions, nStates), P[s, a, s'] = Pr(s' | s, a)
        self.discount = mdp.discount
        self.nStates = mdp.nStates
        self.nActions = mdp.nActions
        self.device = mdp.device

    def computeVfromQ(self, Q):
        """Return the highest action value in each state."""

        return torch.max(Q, dim=1).values

    def computeQfromV(self, V):
        """Compute one discounted backup from the state values."""

        return self.R + self.discount * torch.matmul(self.P, V)

    def extractMaxPifromQ(self, Q):
        """Return greedy action indices, breaking ties in favor of UP."""

        return torch.argmax(Q, dim=1)

    def valueIterationStep(self, Q):
        """Apply a synchronous Bellman optimality update to the full Q-table."""

        return self.computeQfromV(self.computeVfromQ(Q))

    def valueIteration(self, initialQ, tolerance=0.01, max_iterations=10000):
        """Return policy, values, update count and final max absolute Q change.

        Stop when the change is at most tolerance or the iteration cap is
        reached. The caller can inspect the last change to distinguish them.
        """

        Q = initialQ.clone()
        iterId = 0
        epsilon = float("inf")
        for _ in range(max_iterations):
            Q_next = self.valueIterationStep(Q)
            epsilon = torch.max(torch.abs(Q_next - Q)).item()
            Q = Q_next
            iterId += 1
            if epsilon <= tolerance:
                break
        pi = self.extractMaxPifromQ(Q)
        V = self.computeVfromQ(Q)
        return pi, V, iterId, epsilon
