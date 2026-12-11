import numpy as np
import time

def valid_actions(board_state : tuple[int,int,int,int], roll : int, F):
    """
    takes in board state [p1, p2, p1', p2'] and roll
    returns [0,1], [0], [1], or ['PASS']
    0 is move pawn 1, 1 is move pawn 2, 'PASS' is no valid moves
    """

    possible_actions = []

    # Check each of the active player's pawns
    for i, s in enumerate(board_state[0:2]):
        
        #pawn can only move out of home with roll 6
        if s == 0 and roll != 6:
            continue
        #pawn cannot move beyond the final square
        elif s + roll > F:
            continue
        else:
            #pawn can move to any valid square
            possible_actions.append(i)
    
    if len(possible_actions) > 0:
        return possible_actions
    # If no valid actions, return 'PASS'
    else:
        return ['PASS']



def op_pos_to_own_coord(op_pos, L):
    """
    Convert opponent's position to active player's coordinate system
    """
    return ((op_pos - 1 + L//2) % L) + 1

def make_step(board_state : tuple[int,int,int,int], roll, action, L, ):

    """
    takes in the current board state, a dice roll, and an action.
    Returns the next board state.

    Board is in format [p1, p2, p1', p2'] where p1 and p2 are the active player's 
    pawns and p1' and p2' are the opponent's pawns, and p1>=p2 and p1'>=p2'
    """
    Q = L // 4
    offset = round(8 * Q / 13)
    SAFE_SQUARES = {k * Q + 1 for k in range(4)} | {k * Q + 1 + offset for k in range(4)}
    # Create a copy of the board state to modify
    next_board_state = list(board_state)

    if action != 'PASS':
        #action is index of pawn to move, either 0 or 1

        if next_board_state[action] == 0:
            #if p = 0, only possible n is 6 and pawn is moved out to 1
            # and move is only valid if roll is 6, which is checked in valid_actions
            next_board_state[action] = 1

        else:
            #move pawn forward by roll
            next_board_state[action] += roll

        #track the new position of the moved pawn
        new_pos_moved_pawn = next_board_state[action]

        #Now if move is a knockout
        #Knockouts can't happen in home, final stretch or on safe squares
        if 1 <= new_pos_moved_pawn <= L-1 and new_pos_moved_pawn not in SAFE_SQUARES:
            #2,3 index for opponent's pawns
            for i in (2, 3):
                op_pos = next_board_state[i]

                # if op_pos i 0 or > L-1, knockout not possible and 
                # transformation to active player's could fail
                if 1 <= op_pos <= L-1:
                    if new_pos_moved_pawn == op_pos_to_own_coord(op_pos, L):
                        #move knocked out pawn to home 
                        next_board_state[i] = 0

    #sort board
    next_board_state[0:2] = sorted(next_board_state[0:2], reverse=True)
    next_board_state[2:4] = sorted(next_board_state[2:4], reverse=True)

    return tuple(next_board_state)


def solve(gamma = 0.9999, epsilon = 1e-4, max_iter = 100, L = 52):
    """
    Solve ludo game for 2 players using VI, with a given board length L, 
    discount factor gamma, convergence threshold epsilon, 
    and maximum iterations max_iter.

    gamma < 1 only to ensure convergence since looping is possible
    should be close to 1 to not penalise longer games too much
    """
    F = L-1+6
    #create mapping of board states to indices in value function
    #since internal order of pawns doesn't matter, we can reduce a 4D state space to a 2D state space of pairs
    #of pawns, where each pair is sorted in descending order
    #so pairs are basically [(0,0), (1,0), (1,1), (2,0), (2,1), (2,2), ..., (F,F)]
    #and state space are identical for both players
    pairs = [(p1, p2) for p1 in range(F+1) for p2 in range(p1 + 1)]

    # create a dictionary mapping each pair to its index 
    # because we will need to look up the index of a pair in the value function quickly
    # index is the index of the pair in the list of pairs 
    pair_to_idx = {pair: i for i, pair in enumerate(pairs)}

    #Create Valuegrid, with coords (idx1, idx2),
    # where idx1, idx2 are indice of active, opponent's pawn coordinates in pairs list
    V = np.zeros((len(pairs), len(pairs)))
    #We need to know size of the state space.
    num_pairs = len(pairs)

    
    win_idx = num_pairs - 1

    # Set the terminal states in the value function
    # Win state is when the active player has both pawns in the final position (F, F)
    V[-1, :] = 1.0

    #Lose state is when the opponent has both pawns in the final position (F, F)
    #not overwriting board_state = (F, F, F, F) 
    V[:-1, -1] = -1.0

    # Create an empty array for transition mapping, initialized with -1
    next_i1 = np.full((num_pairs,num_pairs, 6, 2), -1, dtype=int)
    next_i2 = np.full((num_pairs,num_pairs, 6, 2), -1, dtype=int)

    t0 = time.time()
    # Create transition mapping
    # iterating over all possible pairs of active player's pawns (outer loop) and opponent's pawns (inner loop)
    for idx in range(len(pairs)-1):
        if idx % 300 == 0:
            #Updare progress every 300 iterations
            print(f"Making transition mapping: {idx}/{num_pairs} ({time.time() - t0:.1f}s)", flush=True)

        #active player's pawns
        p1, p2 = pairs[idx]
        for op_idx in range(len(pairs)-1):
            #opponent's pawns
            op1, op2 = pairs[op_idx]
            #board state 
            b = (p1, p2, op1, op2)
            #next state dependant on dice roll after action
            for n in range(1,7):
                #iterate through valid actions for the current board state and dice roll
                for i, a in enumerate(valid_actions(b, n, F)):
                    #make step to get the next board state after taking action a with roll n
                    b_next = make_step(b, n, a, L)
                    #get the indices of the next board state for both active player and opponent
                    new_idx1 = pair_to_idx[(b_next[0], b_next[1])]
                    new_idx2 = pair_to_idx[(b_next[2], b_next[3])]
                    #store the indices in the transition mapping arrays
                    next_i1[idx, op_idx, n-1, i] = new_idx1
                    next_i2[idx, op_idx, n-1, i] = new_idx2
        # After iteration, we have map of all possible transitions from a current board 
        # state (idx, op_idx) for each dice roll (n), only over valid actions (i)


    print(f"Transition mapping done ({time.time() - t0:.1f}s)", flush=True)


    #start value iteration
    #iterations are one sweep over all states

    start_time = time.time()
    for iteration in range(max_iter):
        iter_start = time.time()
        #delta to see if convergence is reached
        delta = 0.0
        # iterate over all pairs of active player's pawns and opponent's pawns in reverse order
        # so that we start from final states with known values

        for idx1 in range(num_pairs - 2, -1, -1):
            #idx1 is the index of the active player's pawns
            for idx2 in range(num_pairs - 2, -1, -1):
                #idx2 is the index of the opponent's pawns
                
                #total_val is expected val , summed over all dice rolls
                total_val = 0.0

                for n in range(1,7):
                    #for each dice roll, we will find the best action and its value
                    val = -1e6
                    #go over all valid actions for the current board state and dice roll
                    for a_idx in range(2):
                        #new_idx1 and new_idx2 are the indices of the next board state after taking action a_idx with roll n
                        new_idx1 = next_i1[idx1, idx2, n-1, a_idx]

                        #if the new state is invalid (action not valid) we break to get to the next roll
                        if new_idx1 == -1:
                            break

                        new_idx2 = next_i2[idx1, idx2, n-1, a_idx]

                        #if the new state is a winning state
                        if new_idx1 == win_idx:
                            q = 1.0
                        #if roll = 6, the player gets another turn, so we use the value of the next state
                        # in perspective of current player
                        elif n == 6:
                            q = gamma * V[new_idx1, new_idx2]
                        #else, turn goes to opponent, so we use the value of the next state in perspective of
                        # opponent, so the negative sign
                        else:
                            q = -gamma * V[new_idx2, new_idx1]

                        #if the current action is better than the previous best action,
                        #we update the best value for this roll
                        if q > val:
                            val = q
                    
                    #add best val for this roll to total_val
                    total_val += val

                #average over all rolls to get the expected value for the current board state
                exp_v = total_val / 6

                #update the value function and check for convergence
                diff = abs(exp_v - V[idx1, idx2])
                if diff > delta:
                    #update delta to the maximum change observed in this iteration
                    delta = diff
                #update the value function for the current board state
                V[idx1, idx2] = exp_v


        #Update the elapsed time for this iteration and total elapsed time, as well as
        #print the expected value of start state and delta for iteration
        iter_time = time.time() - iter_start
        total_elapsed = time.time() - start_time
        print(
            f"Iter {iteration:03d} | "
            f"Delta: {delta:.6f} | "
            f"V[0,0]: {V[0, 0]:+.5f} | "
            f"Sweep: {iter_time:.2f}s | Total: {total_elapsed:.1f}s"
        )
        if delta < epsilon:
            print(f"Converged after {iteration} iterations")
            break

    #final expected value of the start state (both players at home)
    print(V[0,0])
    #save the value function map to a numpy file for later use
    np.save(f"ludo_2p_values_{L}.npy", V)


if __name__ == "__main__":
    solve( L = 52)