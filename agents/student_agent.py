"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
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
        self.calls = 0

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        ply = 2 * self.calls + player - 1
        self.calls += 1
        search = _Search(board, reserves, player, ply,
                         start + min(1.65, STEP_TIME_LIMIT - 0.25))
        move = search.choose()
        self.last_depth = search.completed_depth
        self.last_nodes = search.nodes
        return move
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


class _SearchTimeout(Exception):
    pass


class _Search:
    WIN = 10000
    TABLE_LIMIT = 60000

    def __init__(self, board, reserves, player, ply, deadline):
        self.deadline = deadline
        self.player = player
        self.remaining = MAX_PLIES - ply
        self.nodes = 0
        self.completed_depth = 0
        self.value = 0
        self.table = {}
        self.stacks = [0] * 16
        self.owners = [0] * 16
        self.sizes = [-1] * 16
        self.masks = [0, 0, 0]
        self.board_code = 0
        self.reserve = reserves[1:3].reshape(6).tolist()
        self.reserve_code = sum(n << (2 * i) for i, n in enumerate(self.reserve))
        obstacle = -1
        for i, cell in enumerate(board.reshape(16, 3).tolist()):
            if cell[0] == OBSTACLE:
                obstacle = i
                self.sizes[i] = 3
            else:
                self._set_cell(i, cell[0] | (cell[1] << 2) | (cell[2] << 4))
        self.lines = tuple(sum(1 << (r * 4 + c) for r, c in line)
                           for line in LINES[WIN_LENGTH]
                           if all(r * 4 + c != obstacle for r, c in line))

    def _set_cell(self, i, stack):
        self.board_code ^= (self.stacks[i] ^ stack) << (6 * i)
        previous = self.owners[i]
        if previous:
            self.masks[previous] &= ~(1 << i)
        self.stacks[i] = stack
        if stack >> 4:
            owner, size = stack >> 4, 2
        elif (stack >> 2) & 3:
            owner, size = (stack >> 2) & 3, 1
        else:
            owner, size = stack & 3, 0 if stack else -1
        self.owners[i], self.sizes[i] = owner, size
        if owner:
            self.masks[owner] |= 1 << i

    def _moves(self, side):
        moves = []
        destinations = [[i for i, top in enumerate(self.sizes) if top < size]
                        for size in range(3)]
        for size in range(3):
            if self.reserve[(side - 1) * 3 + size]:
                moves.extend((-1, dest, size) for dest in destinations[size])
        if ALLOW_MOVES:
            for src, owner in enumerate(self.owners):
                if owner == side:
                    size = self.sizes[src]
                    moves.extend((src, dest, size) for dest in destinations[size])
        return moves

    def _has_move(self, side):
        largest = -1
        for size in range(3):
            if self.reserve[(side - 1) * 3 + size]:
                largest = size
        if ALLOW_MOVES:
            for i, owner in enumerate(self.owners):
                if owner == side and self.sizes[i] > largest:
                    largest = self.sizes[i]
        return largest >= 0 and any(size < largest for size in self.sizes)

    def _apply(self, move, side):
        src, dest, size = move
        old_src = self.stacks[src] if src >= 0 else 0
        old_dest = self.stacks[dest]
        if src >= 0:
            self._set_cell(src, old_src & ~(3 << (2 * size)))
        else:
            index = (side - 1) * 3 + size
            self.reserve[index] -= 1
            self.reserve_code -= 1 << (2 * index)
        self._set_cell(dest, old_dest | (side << (2 * size)))
        return old_src, old_dest

    def _undo(self, move, side, previous):
        src, dest, size = move
        self._set_cell(dest, previous[1])
        if src >= 0:
            self._set_cell(src, previous[0])
        else:
            index = (side - 1) * 3 + size
            self.reserve[index] += 1
            self.reserve_code += 1 << (2 * index)

    def _terminal(self, side, ply):
        # The player now to move has priority if both players have a line.
        for who in (side, 3 - side):
            occupied = self.masks[who]
            if any(occupied & line == line for line in self.lines):
                return self.WIN - ply if who == side else -self.WIN + ply
        return None

    def _evaluate(self, side):
        mine, theirs = self.masks[side], self.masks[3 - side]
        value = 0
        for line in self.lines:
            a, b = mine & line, theirs & line
            if not b:
                value += a.bit_count() ** 3
            elif not a:
                value -= b.bit_count() ** 3
        return value

    def _ordered(self, moves, side, preferred):
        if preferred in moves:
            yield preferred
        ranked = []
        for move in moves:
            if move == preferred:
                continue
            previous = self._apply(move, side)
            try:
                terminal = self._terminal(3 - side, 0)
                score = -terminal if terminal is not None else self._evaluate(side)
            finally:
                self._undo(move, side, previous)
            ranked.append((score, move))
        if time.perf_counter() >= self.deadline:
            raise _SearchTimeout
        ranked.sort(key=lambda item: item[0], reverse=True)
        for score, move in ranked:
            yield move

    def _search(self, side, depth, alpha, beta, remaining, ply):
        self.nodes += 1
        if time.perf_counter() >= self.deadline:
            raise _SearchTimeout
        terminal = self._terminal(side, ply)
        if terminal is not None:
            return terminal, None
        if remaining <= 0:
            return 0, None
        if not self._has_move(side):
            if ALLOW_MOVES:
                return -self.WIN + ply, None
            if not self._has_move(3 - side):
                return 0, None
            value, _ = self._search(3 - side, max(0, depth - 1), -beta, -alpha,
                                    remaining - 1, ply + 1)
            return -value, None
        if depth == 0:
            return self._evaluate(side), None
        key = (self.board_code, self.reserve_code, side, remaining)
        entry = self.table.get(key)
        preferred = entry[3] if entry else None
        if entry and entry[0] >= depth:
            _, value, bound, best = entry
            if bound == 0:
                return value, best
            if bound == 1:
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)
            if alpha >= beta:
                return value, best
        alpha_start, beta_start = alpha, beta
        best_value, best_move = -2 * self.WIN, None
        for move in self._ordered(self._moves(side), side, preferred):
            previous = self._apply(move, side)
            try:
                value, _ = self._search(3 - side, depth - 1, -beta, -alpha,
                                        remaining - 1, ply + 1)
                value = -value
            finally:
                self._undo(move, side, previous)
            if value > best_value:
                best_value, best_move = value, move
            alpha = max(alpha, best_value)
            if alpha >= beta:
                break
        bound = 2 if best_value <= alpha_start else 1 if best_value >= beta_start else 0
        if key in self.table or len(self.table) < self.TABLE_LIMIT:
            self.table[key] = (depth, best_value, bound, best_move)
        return best_value, best_move

    def choose(self):
        moves = self._moves(self.player)
        if not moves:
            return None
        best = moves[0]
        for depth in range(1, min(64, self.remaining) + 1):
            try:
                value, move = self._search(self.player, depth, -2 * self.WIN,
                                            2 * self.WIN, self.remaining, 0)
            except _SearchTimeout:
                break
            if move is not None:
                best = move
            self.completed_depth, self.value = depth, value
            if abs(value) >= self.WIN - MAX_PLIES:
                break
        src, dest, size = best
        return Move(None if src < 0 else divmod(src, 4), divmod(dest, 4), size)
