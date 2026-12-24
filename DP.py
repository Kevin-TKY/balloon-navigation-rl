"""
Finite-horizon dynamic programming (Section 3 of the handout).

Student code goes here. Complete the functions marked TODO X.X. Do not
change function names, argument lists, or return types.
"""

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
        """
        TODO 3.1.1
        Given V_{t+1}, return Q_t using the Bellman equation

            Q_t(s, a) = R(s, a) + E_{s' ~ P(.|s,a)}[V_{t+1}(s')]

        Parameter V_next: value function at time t+1
        Precondition: a Tensor of shape (nStates,)

        Returns: a Tensor of shape (nStates, nActions)
        """
        # TODO 3.1.1: BEGIN
        return self.R + torch.matmul(self.P, V_next)
        # TODO 3.1.1: END

    def dynamicProgramming(self):
        """
        TODO 3.1.2
        Run the backward recursion of Section 3.3, starting from
        V*_H(s) = 0 for all s and working back to t = 0. Use
        self.computeQfromV at each step.

        Returns: (pi, V)
          pi: a LongTensor of shape (horizon, nStates), pi[t] = pi*_t, with
            ties broken toward the lowest action index (UP=0), as
            torch.argmax does
          V: a Tensor of shape (horizon, nStates), V[t] = V*_t
        """
        # TODO 3.1.2: BEGIN
        pi = torch.zeros((self.horizon, self.nStates), dtype=torch.long, device=self.device)
        V = self.R.new_zeros((self.horizon, self.nStates))
        V_next = self.R.new_zeros(self.nStates)
        for t in range(self.horizon - 1, -1, -1):
            Q = self.computeQfromV(V_next)
            V[t], pi[t] = torch.max(Q, dim=1)
            V_next = V[t]
        return pi, V
        # TODO 3.1.2: END
