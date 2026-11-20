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
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin
        
        moves = get_valid_moves(board, reserves, player)
        safe = [] 

        for mv in moves:


        return random_move(board, reserves, player)



########## HELPERS ###########

#alpha-beta pruning
def MaxValue(s,alpha,beta):
    if cutoff(s):
        return Evaluations(s)
    for s_prime in Successors(s):
        alpha = max(alpha, MinValue(s_prime, alpha, beta))
        if alpha >= beta:
            return beta
    return alpha

def MinValue(s, alpha, beta):
    if cutoff(s):
        return Evaluation(s)
    for s_prime in Successors(s):
        beta = min(beta, MaxValue(s_prime, alpha, beta))
        if alpha >= beta:
            return alpha
    return beta

def numCol(board, player):
    """Returns the max number of top pieces a player has in a row.
    """
    view = top_view(board)
    cols = [0] * 4
    rows = [0] * 4
    diag = [0] * 2

    for i in range(0,3):
        for j in range(0,3):
            if view(i, j) == player:
                rows[i] = rows[i] + 1
                cols[i] = cols[i] + 1
            if (i == j):
                diag[0] = diag[0] + 1
            if (i+j == 3):
                diag[1] = diag[1] + 1

    mCols = max(cols)
    mRows = max(rows)
    mDiag = max(diag)

    return max(mDiag, max(mCols, mRows))