"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

#function after taken directly from greedy_agent.py
def after(board, reserves, player, move):
    """Return the position after `player` plays `move`. The original arrays are not changed.

    Takes:   board, reserves - the position before the move.
             player          - the player who moves, 1 or 2.
             move            - a legal Move for that player.
    Returns: (board, reserves), new arrays with the move played.
    Example: b2, r2 = after(board, reserves, 1, Move(None, (0, 0), LARGE))
    """
    b, r = copy_state(board, reserves)
    execute_move(b, r, player, move)
    return b, r

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        return alpha_beta_decision(board, reserves, player, opponent)
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin
        
        # steps = 1

        # # L6 p.31
        # moves = get_valid_moves(board, reserves, player)
        # best_move = None
        # alpha = -np.inf
        # beta = +np.inf
        # for move in moves:
        #     board_after_move, reserves_after_move = after(board, reserves, player, move)
        #     value_of_move = MinValue(board_after_move, reserves_after_move, player, alpha, beta, steps)
        #     if value_of_move > alpha:
        #         alpha = value_of_move
        #         best_move = move
        # return best_move
            
        # safe = []
        # # initialize alpha and beta, extremes out of range (instead of infinity) (why?)
        # # hueristic is number of spaces away from win (0-4)
        # alpha = -1
        # beta = 10

        # # alpha beta pruning as main alg -- see helpers below
        # # determine when to stop based on time
        # # current hueristic: how many pieces away from a win
        # # things to consider: order of moves checked, number of moves checked (possibly MCTS)

        # return random_move(board, reserves, player)


########## HELPERS ###########

def alpha_beta_decision(board, reserves, player, opponent):
    def MaxValue(board, reserves, alpha, beta, steps) -> float:
        # we're on the player side, trying to maximize value
        winner=check_winner(board, opponent)
        if steps==0 or winner != 0: # when the search should end 
            if winner == player: return +1000
            elif winner == opponent: return -1000
            return heuristicB(board, player) # what's the heuristic value of this state?
        for move in get_valid_moves(board, reserves, player):
            board_after_move, reserve_after_move = after(board, reserves, player, move)
            alpha = max(alpha, MinValue(board_after_move, reserve_after_move, alpha, beta, steps-1))
            if alpha >= beta:
                return beta
        return alpha
    
    def MinValue(board, reserves, alpha, beta, steps) -> float:
        # we're on the opponent side, trying to minimize value
        winner=check_winner(board, player)
        if steps==0 or winner != 0: # when the search should end 
            if winner == player: return +1000
            elif winner == opponent: return -1000
            return heuristicB(board, player) # what's the heuristic value of this state?
        for move in get_valid_moves(board, reserves, opponent):
            board_after_move, reserve_after_move = after(board, reserves, opponent, move)
            beta = min(beta, MaxValue(board_after_move, reserve_after_move, alpha, beta, steps-1))
            if alpha >= beta:
                return alpha
        return beta

    # L6 p.31
    best_move = None
    alpha = -np.inf
    beta = +np.inf
    steps=3
    for move in get_valid_moves(board, reserves, player):
        board_after_move, reserves_after_move = after(board, reserves, player, move)
        value_of_move = MinValue(board_after_move, reserves_after_move, alpha, beta, steps-1)
        if value_of_move > alpha:
            alpha = value_of_move
            best_move = move
    return best_move

#simple possible hueristic
#maybe use inverse, "how many moves away" vs "how many in a row"
def numCol(board, player):
    """Returns the max number of top pieces a player has in a row.
    """
    owners, sizes = top_view(board)
    cols = [0] * 4
    rows = [0] * 4
    diag = [0] * 2

    for i in range(4):
        for j in range(4):
            if owners[i, j] == player:
                rows[i] = rows[i] + 1
                cols[j] = cols[j] + 1
                if (i == j):
                    diag[0] = diag[0] + 1
                if (i+j == 3):
                    diag[1] = diag[1] + 1

    mCols = max(cols)
    mRows = max(rows)
    mDiag = max(diag)

    return max(mDiag, max(mCols, mRows))

def heuristicA(board, player):
    opponent=3-player
    return numCol(board, player) - numCol(board, opponent)

_EVAL_LINES = ((0,1,2,3),(4,5,6,7),(8,9,10,11),(12,13,14,15),
               (0,4,8,12),(1,5,9,13),(2,6,10,14),(3,7,11,15),
               (0,5,10,15),(3,6,9,12))

def heuristicB(board, player):
    cells = board.reshape(16, 3).tolist()
    owners = [cell[2] or cell[1] or cell[0] for cell in cells]
    opponent = 3 - player
    score = 0
    for line in _EVAL_LINES:
        mine = theirs = 0
        for index in line:
            owner = owners[index]
            if owner == OBSTACLE:
                break
            if owner == player:
                mine += 1
            elif owner == opponent:
                theirs += 1
        else:
            if theirs == 0:
                score += mine ** 3
            elif mine == 0:
                score -= theirs ** 3
    return score
