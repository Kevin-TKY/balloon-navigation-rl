"""Finite-horizon planning by backward induction."""

import torch


class DynamicProgramming:
    def __init__(self, mdp):
        self.R = mdp.R  # (nStates, nActions)
        self.P = mdp.P  # (nStates, nActions, nStates), P[s, a, s'] = Pr(s' | s, a)
        self.horizon = mdp.horizon
        self.nStates = mdp.nStates
        self.nActions = mdp.nActions
        self.device = mdp.device

    def computeQfromV(self, V_next):
        """Back up the next value vector to all state–action pairs."""

        return self.R + torch.matmul(self.P, V_next)

    def dynamicProgramming(self):
        """Return the greedy policy and values for each time and state.

        Both tensors have shape (horizon, nStates). The terminal value is zero.
        The first action (UP) wins ties.
        """

        pi = torch.zeros((self.horizon, self.nStates), dtype=torch.long, device=self.device)
        V = self.R.new_zeros((self.horizon, self.nStates))
        V_next = self.R.new_zeros(self.nStates)
        for t in range(self.horizon - 1, -1, -1):
            Q = self.computeQfromV(V_next)
            V[t], pi[t] = torch.max(Q, dim=1)
            V_next = V[t]
        return pi, V
