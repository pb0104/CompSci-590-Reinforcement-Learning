# # COMPSCI 590.07 Assignment 1: MDPs and Value Functions

# Name: **Pranshul Bhatnagar**
# NetID: **Pb251**


import copy
import numpy as np
from mdp import MDP
import tools

#=========================================================================================================================
# Section 1: Defining MDPs
#=========================================================================================================================

# [GRADED]
class GridWorld(MDP):
    def __init__(self, gamma: float = 0.9):
        """
                Construct the GridWorld MDP tensors.
          - T: transition tensor, shape (A, S, S)
              T[a, s, s'] = P(S_{t+1} = s' | S_t = s, A_t = a)
              Example: T[0, 0, 4] = 0.9 (probability of transitioning to state 4 from state 0
                   upon taking action NORTH)
          - R: expected immediate rewards, shape (A, S)
              R[a, s] = E[R_{t+1} | S_t = s, A_t = a]
              Example: R[0, 4] = 0 (the reward from the current state 4 taking action NORTH)
          - p0: initial state distribution, shape (S,)
              p0[s] = P(S_0 = s)
              Example: p0[0] = 1.0 (the agent always starts at state 0)

          For clarity, we first construct one transition matrix per action:
          - T_up, T_down, T_left, T_right ∈ R^{S×S}
            T_up[s, s'] = P(S_{t+1} = s' | S_t = s, A_t = UP)
            (analogously for the other actions)

          These action-specific matrices are then stacked into the full tensor:
          T[UP] = T_up, T[DOWN] = T_down, T[LEFT] = T_left, T[RIGHT] = T_right.

          Each row T[a, s, :] is a probability distribution (sums to 1). Invalid moves
        (e.g., into walls or obstacles) must be handled according to the GridWorld rules.
        """

        state_size = 11
        action_size = 4

        p0 = np.zeros(state_size)
        p0[0] = 1.0

        T_up = np.array([
            # ROW 1
            [0.1, 0.1, 0.0, 0.0,
             0.8,      0.0, 0.0,
             0.0, 0.0, 0.0, 0.0],
            [0.1, 0.8, 0.1, 0.0,
             0.0,      0.0, 0.0,
             0.0, 0.0, 0.0, 0.0],
            [0.0, 0.1, 0.0, 0.1,
             0.0,      0.8, 0.0,
             0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.1, 0.1,
             0.0,      0.0, 0.8,
             0.0, 0.0, 0.0, 0.0],

            # ROW 2
            [0.0, 0.0, 0.0, 0.0,
             0.2,      0.0, 0.0,
             0.8, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0,
             0.0,      0.1, 0.1,
             0.0, 0.0, 0.8, 0.0],
            [0.0, 0.0, 0.0, 0.0,
             0.0,      0.0, 1.0,
             0.0, 0.0, 0.0, 0.0],

            # ROW 3
            [0.0, 0.0, 0.0, 0.0,
             0.0,      0.0, 0.0,
             0.9, 0.1, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0,
             0.0,      0.0, 0.0,
             0.1, 0.8, 0.1, 0.0],
            [0.0, 0.0, 0.0, 0.0,
             0.0,      0.0, 0.0,
             0.0, 0.1, 0.8, 0.1],
            [0.0, 0.0, 0.0, 0.0,
             0.0,      0.0, 0.0,
             0.0, 0.0, 0.0, 1.0],
        ])

        T_right = np.array([
            # ROW 1
            [0.1, 0.8, 0.0, 0.0,
             0.1,      0.0, 0.0,
             0.0, 0.0, 0.0, 0.0],
            [0.0, 0.2, 0.8, 0.0,
             0.0,      0.0, 0.0,
             0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.1, 0.8,
             0.0,      0.1, 0.0,
             0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.9,
             0.0,      0.0, 0.1,
             0.0, 0.0, 0.0, 0.0],

            # ROW 2
            [0.1, 0.0, 0.0, 0.0,
             0.8,      0.0, 0.0,
             0.1, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.1, 0.0,
             0.0,      0.0, 0.8,
             0.0, 0.0, 0.1, 0.0],
            [0.0, 0.0, 0.0, 0.0,
             0.0,      0.0, 1.0,
             0.0, 0.0, 0.0, 0.0],

            # ROW 3
            [0.0, 0.0, 0.0, 0.0,
             0.1,      0.0, 0.0,
             0.1, 0.8, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0,
             0.0,      0.0, 0.0,
             0.0, 0.2, 0.8, 0.0],
            [0.0, 0.0, 0.0, 0.0,
             0.0,      0.1, 0.0,
             0.0, 0.0, 0.1, 0.8],
            [0.0, 0.0, 0.0, 0.0,
             0.0,      0.0, 0.0,
             0.0, 0.0, 0.0, 1.0],
        ])

        """
        We have provided the tranistion arrays for actions move NORTH (T_up)
        and move EAST (T_right). We expect you to fill in the values for move
        SOUTH (T_down) and WEST (T_left). Additionally, you have to implement
        the reward tensor R.
        """

        ### START CODE HERE ###

        # fill in T_down
        T_down = np.array([
        # ROW 1
        [0.9, 0.1, 0.0, 0.0,
        0.0,      0.0, 0.0,
        0.0, 0.0, 0.0, 0.0],  # s=0

        [0.1, 0.8, 0.1, 0.0,
        0.0,      0.0, 0.0,
        0.0, 0.0, 0.0, 0.0],  # s=1

        [0.0, 0.1, 0.8, 0.1,
        0.0,      0.0, 0.0,
        0.0, 0.0, 0.0, 0.0],  # s=2

        [0.0, 0.0, 0.1, 0.9,
        0.0,      0.0, 0.0,
        0.0, 0.0, 0.0, 0.0],  # s=3

        # ROW 2
        [0.8, 0.0, 0.0, 0.0,
        0.2,      0.0, 0.0,
        0.0, 0.0, 0.0, 0.0],  # s=4

        [0.0, 0.0, 0.8, 0.0,
        0.0,      0.1, 0.1,
        0.0, 0.0, 0.0, 0.0],  # s=5

        [0.0, 0.0, 0.0, 0.0,
        0.0,      0.0, 1.0,
        0.0, 0.0, 0.0, 0.0],  # s=6

        # ROW 3
        [0.0, 0.0, 0.0, 0.0,
        0.8,      0.0, 0.0,
        0.1, 0.1, 0.0, 0.0],  # s=7

        [0.0, 0.0, 0.0, 0.0,
        0.0,      0.0, 0.0,
        0.1, 0.8, 0.1, 0.0],  # s=8

        [0.0, 0.0, 0.0, 0.0,
        0.0,      0.8, 0.0,
        0.0, 0.1, 0.0, 0.1],  # s=9

        [0.0, 0.0, 0.0, 0.0,
        0.0,      0.0, 0.0,
        0.0, 0.0, 0.0, 1.0],  # s=10
        ])

        T_left = np.array([
        [0.9, 0.0, 0.0, 0.0,
        0.1,      0.0, 0.0,
        0.0, 0.0, 0.0, 0.0],

        [0.8, 0.2, 0.0, 0.0,
        0.0,      0.0, 0.0,
        0.0, 0.0, 0.0, 0.0],

        [0.0, 0.8, 0.1, 0.0,
        0.0,      0.1, 0.0,
        0.0, 0.0, 0.0, 0.0],

        [0.0, 0.0, 0.8, 0.1,
        0.0,      0.0, 0.1,
        0.0, 0.0, 0.0, 0.0],

        [0.1, 0.0, 0.0, 0.0,
        0.8,      0.0, 0.0,
        0.1, 0.0, 0.0, 0.0],

        [0.0, 0.0, 0.1, 0.0,
        0.0,      0.8, 0.0,
        0.0, 0.0, 0.1, 0.0],

        [0.0, 0.0, 0.0, 0.0,
        0.0,      0.0, 1.0,
        0.0, 0.0, 0.0, 0.0],

        [0.0, 0.0, 0.0, 0.0,
        0.1,      0.0, 0.0,
        0.9, 0.0, 0.0, 0.0],

        [0.0, 0.0, 0.0, 0.0,
        0.0,      0.0, 0.0,
        0.8, 0.2, 0.0, 0.0],

        [0.0, 0.0, 0.0, 0.0,
        0.0,      0.1, 0.0,
        0.0, 0.8, 0.1, 0.0],

        [0.0, 0.0, 0.0, 0.0,
        0.0,      0.0, 0.0,
        0.0, 0.0, 0.0, 1.0],])


        R = np.zeros((action_size, state_size))
        R[:, 10] = 1.0
        R[:, 6]  = -1.0


        T = np.stack([T_up, T_right, T_down, T_left])
        # make T and R
        T = np.stack([T_up, T_right, T_down, T_left], axis=0)
        R = np.zeros((4, 11))
        R[:, 10] = 1.0
        R[:, 6] = -1.0

        ### END CODE HERE ###

        # Initialize MDP
        super().__init__(T, R, p0, gamma=gamma)


mdp = GridWorld()
U = np.zeros(mdp.state_size)
state = 0
U[state]
state = 0
value = 1
U[state] = value
U

for s, u in enumerate(U):
    print(f'State {s} has value {u}')

pi = np.zeros((mdp.state_size), dtype=int)

state = 0
pi[state]




pi[state] = 1 # choose action 1 (or move EAST) at state 0
pi

for s, a in enumerate(pi):
    print('pi(S={s}) = {a}'.format(s=s, a=a))

tools.plot(U, pi)


mdp.S
mdp.A

for s in mdp.S:
    print(f"State {s} is terminal: {mdp.terminal(s)}")

state = 6
action = 1
transitions = mdp.transitions(state, action)
transitions

for s_, (r, p) in enumerate(transitions):
    print(f'p(S\'={s_} | S={state}, A={action}) = {p.round(3)}')

#=========================================================================================================================
# Section 2: Policy Evaluation
#=========================================================================================================================

# [GRADED]
def lookahead(mdp, U, s, a) -> float:
    """
    Find a new U according to the one-state look ahead.

    IMPORTANT NOTE: Remember that indices 6 and 10 are terminal states.
    This means gamma for any transition where the CURRENT state is
    a terminal state should be 0. Make use of the .terminal function!

    """

    G = 0

    ### START CODE HERE ###

    if mdp.terminal(s):
        gamma = 0.0
    else:
        gamma = mdp.gamma

    # 2. main function
    trans = mdp.transitions(s, a)
    for s_p in range(mdp.state_size):
        r = trans[s_p, 0]
        p = trans[s_p, 1]
        G += p * (r + gamma * U[s_p])

    ### END CODE HERE
    return G


# [GRADED]
def iterative_policy_evaluation(mdp, pi, k=1000) -> np.ndarray:
    """
    Iterative policy evaluation.
    This algorithm should iterate over k steps, and apply the `lookahead`
    function over all states at each step. Returns a numpy array.
    """
    U = np.zeros(mdp.state_size)
    ### START CODE HERE ###
    for _ in range(k):
        U_new = np.zeros_like(U)
        # update U
        for s in range(mdp.state_size):
            a = pi[s]
            U_new[s] = lookahead(mdp, U, s, a)

        U = U_new

    ### END CODE HERE
    return U


U = iterative_policy_evaluation(mdp, pi)
tools.plot_gridworld_u(U)


#=========================================================================================================================
# Section 3: Policy Iteration
#=========================================================================================================================


# [GRADED]
def greedy(mdp, U, s) -> int:
    """
    Find the best greedy action by looking ahead with ``U``.
    """
    ### START CODE HERE ###

    # store best action and value
    best_a = 0
    best_v = float("-inf")

    # look for the best action (up, right, down, left)
    for a in range(mdp.action_size):
        val = lookahead(mdp, U, s, a)
        if val > best_v:
            best_a = a
            best_v = val
    return best_a

    ### END CODE HERE ###


def greedy_policy_over_U(mdp, U):
    """
    Return the greedy policy w.r.t. a value function U. Returns a numpy array.
    """
    ### START CODE HERE ###

    best_p = np.zeros(mdp.state_size, dtype=int)

    # update policy
    for s in range(mdp.state_size):
        best_p[s] = greedy(mdp, U, s)

    return best_p

    ### END CODE HERE ###


def policy_iteration(mdp) -> tuple[np.ndarray, np.ndarray]:
    """
    Policy iteration. Refer to Algorithm 7.6 in the book. Returns a numpy array.
    We don't include k here, and just rely on the π == π' condition to exit.
    Returns a tuple of two numpy arrays.
    """
    U = np.zeros(mdp.state_size)
    pi = np.zeros(mdp.state_size, dtype=int)

    ### START CODE HERE ###

    # count iteration
    iter = 0

    while True:
        iter += 1

        # 1. policy evaluation
        U = iterative_policy_evaluation(mdp, pi)

        # 2. greedy
        pi_new = greedy_policy_over_U(mdp, U)

        # 3. convergence
        if np.array_equal(pi, pi_new):
            break

        # 4. update
        pi = pi_new

    print(f"Total iteration: {iter}")

    ### END CODE HERE ###

    return U, pi


# When you are ready to test the policy iteration algorithm, run the cell below.

U, pi = policy_iteration(mdp)

tools.plot(U, pi)
tools.plot_gridworld_u(U)


#=========================================================================================================================
# Section 4: Value Iteration
#=========================================================================================================================


# [GRADED]
def backup(mdp, U, s) -> float:
    """
    Return the maximum backup value over all next actions.
    Refer to algorithm 7.7 in the book.
    """
    ### START CODE HERE ###

    # store v
    best_v = float("-inf")

    # update v
    for a in range(mdp.action_size):
        val = lookahead(mdp, U, s, a)
        if val > best_v:
            best_v = val
    return best_v

    ### END CODE HERE ###


def value_iteration(mdp, k=1000):
    """
    Value iteration. Refer to Algorithm 7.8 in the book.
    """
    U = np.zeros(mdp.state_size)
    pi = np.zeros((mdp.state_size), dtype=int)

    ### START CODE HERE ###

    # find best U
    for _ in range(k):
        U_new = np.zeros_like(U)
        for s in range(mdp.state_size):
            U_new[s] = backup(mdp, U, s)
        U = U_new

    # After U converges, extract greedy policy from U
    for s in range(mdp.state_size):
        pi[s] = greedy(mdp, U, s)

    ### END CODE HERE ###

    return U, pi



U, pi = value_iteration(mdp)

tools.plot(U, pi)

tools.plot_gridworld_u(U)


def value_iteration2(mdp, k=1000):
    U = np.zeros(mdp.state_size)
    pi = np.zeros(mdp.state_size, dtype=int)
    for i in range(k):
        delta = 0
        for s in mdp.S:
            pi[s] = greedy(mdp, U, s)
            U[s] = lookahead(mdp, U, s, pi[s])

    return U, pi


U, pi = value_iteration2(mdp)
tools.plot(U, pi)


#=========================================================================================================================
# Section 5: The Effects of Time Horizons
#=========================================================================================================================

mdp_1 = copy.deepcopy(mdp)
mdp_1.gamma = 0.99

U_1, pi_1 = value_iteration(mdp_1)
tools.plot(U_1, pi_1)


# #### GRADED

mdp_2 = copy.deepcopy(mdp)
mdp_2.gamma = 0.75

U_2, pi_2 = value_iteration(mdp_2)
tools.plot(U_2, pi_2)


#=========================================================================================================================
# Section 6: Non-Monotonic Value Iteration Example
#=========================================================================================================================

# [GRADED]
def value_iteration_non_monotonic_example(mdp, k=100):
    """
    Value iteration that additionally returns U from ALL the iterations, ranging
    from 0 to k. It also returns the index of the state/block with
    non-monotonicity. Inputs are the same as above and therefore we describe
    the return values below:

    U: the optimal value function, same as value_iteration.
    Us: A numpy array of all the U functions over every iteration. The shape
    should be (k + 1, mdp.state_size). Note how this includes your
    initialization for U and therefore it is k + 1.
    pi: the optimal policy
    s_non_monotonic: the index corresponding to the state with non-monotonic
    values.
    """
    U = np.zeros(mdp.state_size)  # initialize U differently
    pi = np.zeros((mdp.state_size), dtype=int)
    Us = []

    ### START CODE HERE ###

    # 1. initialize U
    U[:] = 10.0
    U[7] = 25

    # 2. store U for all iteration
    for _ in range(k):
        U_new = np.zeros_like(U)
        for s in range(mdp.state_size):
            U_new[s] = backup(mdp, U, s)
        U = U_new
        Us.append(U.copy())

    # 3. greedy policy for U
    for s in range(mdp.state_size):
        pi[s] = greedy(mdp, U, s)

    # 4. pick a state that is non-monotonic
    s_non_monotonic = 0
    Us_array = np.array(Us.copy())
    for s in range(mdp.state_size):
        seq = Us_array[:, s]
        diff = np.diff(seq)
        diff[np.abs(diff) < 1e-12] = 0
        if np.any(diff > 0) and np.any(diff < 0):
            s_non_monotonic = s
            break

    ### END CODE HERE ###

    return U, np.array(Us), pi, s_non_monotonic


mdp_all_Us = GridWorld()
mdp_all_Us.gamma = 0.99

_, Us, _, s_non_monotonic = value_iteration_non_monotonic_example(mdp_all_Us)



tools.plot_log_U(Us[:, s_non_monotonic])

#=========================================================================================================================
# Section 7: Convergence and Auto-Stopping Value Iteration
#=========================================================================================================================

# [GRADED]
def value_iteration_dynamic(mdp, theta=1e-6):
    """
    Value iteration that stops dynamically when the change is small.
    This algorithm continues to update the value function until the
    maximum change (Bellman residual) is below the threshold theta.

    Args:
        mdp: The MDP instance (GridWorld).
        theta: The stopping threshold for convergence.

    Returns:
        U: The final optimal value function (numpy array).
        pi: The optimal policy extracted from the final U (numpy array).
        deltas: A array containing the maximum change recorded at each iteration.
    """

    U = np.zeros(mdp.state_size)
    deltas = []

    ### START CODE HERE ###
    delta = float("inf")
    while delta > theta:
        U_new = np.zeros_like(U)
        for s in range(mdp.state_size):
            U_new[s] = backup(mdp, U, s)
        delta = np.max(np.abs(U_new - U))
        deltas.append(delta)
        U = U_new

    ### END CODE HERE ###

    # Extract policy
    pi = greedy_policy_over_U(mdp, U)
    return U, pi, np.array(deltas)


# Test your implementation
U, pi, deltas_for_plot = value_iteration_dynamic(mdp, theta=1e-6)

tools.plot(U, pi)
tools.plot_convergence(deltas_for_plot)

g_values = [0.25, 0.5, 0.75, 0.9, 0.99]
Us = []
pis = []
deltas = []

for gamma in g_values:
    mdp_gamma = copy.deepcopy(mdp)
    mdp_gamma.gamma = gamma
    U, pi, deltas_for_plot = value_iteration_dynamic(mdp_gamma, theta=1e-6)
    Us.append(U)
    pis.append(pi)
    deltas.append(deltas_for_plot)


# For γ= 0.25
print("Gamma (γ) =", g_values[0])
tools.plot(Us[0], pis[0])
tools.plot_convergence(deltas[0])


# For γ= 0.5
print("Gamma (γ) =", g_values[1])
tools.plot(Us[1], pis[1])
tools.plot_convergence(deltas[1])

# For γ= 0.75
print("Gamma (γ) =", g_values[2])
tools.plot(Us[2], pis[2])
tools.plot_convergence(deltas[2])


# For γ= 0.9
print("Gamma (γ) =", g_values[3])
tools.plot(Us[3], pis[3])
tools.plot_convergence(deltas[3])


# For γ= 0.99
print("Gamma (γ) =", g_values[4])
tools.plot(Us[4], pis[4])
tools.plot_convergence(deltas[4])
