"""
Docstring for sutton.gambler_value_iteration

Value Iteration for Gambler's Dilemma

states are the gambler's capital, values from 1 to 100
actions are stakes that can be placed by the gambler 1 to 100-s.
reward is 1 for reaching 100 dollars, 0 everywhere else
"""

import numpy as np

winning_pot = 10
num_states = winning_pot + 1
value_fn = np.zeros(num_states)
value_fn[winning_pot] = 1
p_h = 0.4
gamma = 1.0
eps = 1e-2

# V*(s) = max_a sum_{s'} P(s'|s,a) * [R(s,a,s') + gamma * V*(s')]
# V^pi(s) = E_pi[R(s, a) + gamma * V^pi(s')]
# = sum_a pi(a|s) * sum_{s'} P(s'|s,a) * [R(s,a,s') + gamma * V^pi(s')]
# the value of a state equals the expected immediate reward plus the discounted value of the next state

iteration = 0

while True:
    max_delta = 0
    iteration += 1
    for s in range(1, winning_pot):  # skip terminal states 0 and winning_pot
        old_val = value_fn[s]
        best_val = -1
        for a in range(1, min(s, winning_pot - s) + 1):  # stake between 1 and min(s, winning_pot-s)
            pos_state = s + a
            neg_state = s - a
            # reward is encoded in value_fn[winning_pot] = 1, no separate R needed
            action_val = (
                p_h * value_fn[pos_state]
                + (1 - p_h) * value_fn[neg_state]
            )
            best_val = max(best_val, action_val)

        delta = abs(old_val - best_val)
        max_delta = max(max_delta, delta)
        value_fn[s] = best_val
    print(f'iter {iteration}, max_delta {max_delta:.4f}')
    if max_delta < eps:
        print(f'Converged after {iteration} iterations')
        break

print(value_fn)

    

           


