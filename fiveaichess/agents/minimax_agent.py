import math
import random
import time
import numpy as np

import chess

from chess import Board, Move

from fiveaichess.agents.agent import Agent
from fiveaichess.utilities.utility import Utility


class SearchTimeout(Exception):
    pass

"""
Minimax Agent with alpha-beta pruning
-------------------------------------
This agent uses a search algorithm to evaluate moves.
He can use minimax with or without alpha-beta pruning.
Alpha-beta pruning realises the same output as the classic minimax,
but calculates faster by pruning the branches 
when they are not relevant anymore.

"""

# TODO: Re-run the symmetry test after every change to the search
# Draw handling is implemented for stalemate, insufficient material and the
# 75-move rule. Repetition is handled during search.


class MinimaxAgent(Agent):
    # TODO: Give the agent an own name
    name = "5AIChessAgent"

    author = "Group5"

    # Passed-pawn bonus in pawns, indexed by the rank counted from the pawn's own side (0 = own back rank)
    PASSED_BONUS = (0.0, 0.0, 0.0, 0.10, 0.25, 0.50, 1.00, 0.0)

    def __init__(
        self,
        utility: Utility,
        time_limit_move: float,
        depth: int | None = None,
        policy=None,
        policy_min_depth: int = 2,
        controller=None,
        max_factor: float = 1.0,
    ):
        super().__init__(utility, time_limit_move)
        # Save in class
        self.depth = depth
        # Phase 5: think controller that decides after every finished depth "play now" or "one ply deeper"
        # None = always one ply deeper until the deadline (fixed time per move), so the effect can be measured (ablation)
        self.controller = controller
        # Hard maximum per move = max_factor x the normal budget; 1.0 = no thinking longer (same as before Phase 5)
        self.max_factor = max_factor
        # Phase 4: policy network (NNPolicy) that breaks ties in the order of the quiet moves (after checks, killers, history)
        # None = the handcrafted order (checks first, then killers + history), so the effect can be measured (ablation)
        self.policy = policy
        # Only at nodes with at least this remaining depth: near the leaves the network costs more time than it saves
        self.policy_min_depth = policy_min_depth
        # Measurement of the move ordering (L8): how many cut-offs, and how many on the first move tried
        self.cutoffs = 0
        self.first_move_cutoffs = 0
        self.piece_values= {
                chess.PAWN: 100,
                chess.KNIGHT: 320,
                chess.BISHOP: 330,
                chess.ROOK: 500,
                chess.QUEEN: 900,
                chess.KING: 20000
            }
        self.MATE_SCORE = 100_000
        self.MAX_EXTENSION_PLY = 12
        
                # Transposition table: hash of the position -> (depth, score, flag, best move)
        self.use_tt = True # Switch for the ablation table
        self.tt: dict = {}
        self.TT_MAX_SIZE = 500_000
        self.TT_EXACT, self.TT_LOWER, self.TT_UPPER = 0, 1, 2
        self.tt_hits = 0
        
        self.STAND_PAT_MARGIN = 1.5  # pawns: how far the NN may differ from pure material
        # Passed pawns are counted on top of the clamped NN value, so a pawn close to promotion is not capped by STAND_PAT_MARGIN
        # False = old behaviour, so the effect can be measured (ablation)
        self.use_passed_bonus = True
        # Extra ply for a pawn push to the 7th rank or a promotion; False = old behaviour (ablation)
        self.use_pawn_push_extension = True
        # Opening variation: choose randomly among root moves within this many pawns of the best move; 0.0 = deterministic (ablation)
        self.root_random_margin = 0.10
        # Only in the first plies of the game (len(board.move_stack) below this value)
        self.root_random_until_ply = 20
        # Own generator so a seed can be set for reproducible games: agent.rng.seed(123)
        self.rng = random.Random()
        # Per finished depth: (depth, best move, score (white-positive), nodes, seconds of this depth)
        self.iteration_results: list[tuple[int, Move, float, int, float]] = []
        # TODO: Add transposition table (dict: zobrist hash -> depth, score, flag, best move)
        #       Use chess.polyglot.zobrist_hash(board) as key
        self.killer_moves: dict[int, list[Move]] = {}
        self.history_scores: dict[tuple[chess.Color, int, int], int] = {}
        
        # Late move reductions: late, quiet moves are searched less deep first; False = old behaviour (ablation)
        self.use_lmr = True
        self.LMR_MIN_DEPTH = 3     # only at nodes with at least this remaining depth
        self.LMR_MIN_INDEX = 3     # the first 3 moves in the order are always searched at full depth
        self.lmr_reductions = 0    # statistics for the report
        self.lmr_researches = 0
        
        # Null-move pruning: give the opponent a free move; if we still beat beta, cut off; False = old behaviour (ablation)
        self.use_null_move = True
        self.NULL_MIN_DEPTH = 3
        self.NULL_MARGIN = 0.01    # pawns: width of the null window
        self.null_cutoffs = 0      # statistics for the report
        
        # E3: the policy network decides how deep a move is searched; low-probability quiet moves get one extra ply of reduction
        # False = plain LMR (ablation)
        self.use_policy_lmr = True
        # Relative probability = softmax probability x number of scored moves (1.0 = as likely as average)
        self.POLICY_LOW_REL = 0.25
        self.policy_rel: dict[Move, float] = {}
        self.policy_lmr_hits = 0
        
        # Principal variation search: the first move gets the full window, the others a narrow one first; False = old behaviour (ablation)
        self.use_pvs = True
        self.PVS_MARGIN = 0.01     # pawns: width of the narrow window
        self.pvs_researches = 0    # statistics for the report

    # Sort moves in order to make alpha-beta pruning faster
    def order_moves(self, board: Board, ply: int = 0, depth: int | None = None):
        captures = []
        promotions = []
        pawn_pushes = []
        checks = []
        others = []

        # depth None = the root (called from calculate_move): always use the policy there
        use_policy = self.policy is not None and (depth is None or depth >= self.policy_min_depth)
        self.policy_rel = {}

        for move in board.legal_moves:
            if board.is_capture(move):
                captures.append(move)
            elif move.promotion:
                promotions.append(move)
            elif self.use_pawn_push_extension and self._is_dangerous_pawn_push(board, move):
                pawn_pushes.append(move)
            else:
                board.push(move)
                if board.is_check():
                    checks.append(move)
                else:
                    others.append(move)
                board.pop()

        captures.sort(key=lambda move: self.capture_score(board, move), reverse=True)
        promotions.sort(key=lambda move: self.piece_values[move.promotion], reverse=True)

        killers = self.killer_moves.get(ply, [])

        # Phase 4: the policy network only breaks ties, it never overrides what this search learned (killers, history)
        # Measured on 115 game positions: -7.0% nodes at depth 4, -2.7% at depth 5 (scripts/compare_orderings.py)
        policy_scores = {}
        if use_policy and checks + others:
            scored = checks + others
            raw = self.policy.move_scores(board, scored)
            policy_scores = dict(zip(scored, raw))
            # Softmax over the scored moves, scaled so that 1.0 = average (E3)
            exp = np.exp(raw - raw.max())
            self.policy_rel = dict(zip(scored, exp / exp.sum() * len(scored)))
            # Checks keep their place in front, the network decides the order among them
            checks.sort(key=lambda move: policy_scores[move], reverse=True)

        others.sort(
            key=lambda move: (
                len(killers) - killers.index(move) if move in killers else 0,
                self.history_scores.get(
                    (board.turn, move.from_square, move.to_square),
                    0,
                ),
                # Without policy every move gets 0 here, so the order is exactly the handcrafted one
                policy_scores.get(move, 0),
            ),
            reverse=True,
        )

        return captures + promotions + pawn_pushes + checks + others

    def _material(self, board: Board) -> float:
        # White-positive material in pawns
        total = 0.0
        for piece_type in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            value = self.piece_values[piece_type] / 100
            total += value * (
                len(board.pieces(piece_type, chess.WHITE))
                - len(board.pieces(piece_type, chess.BLACK))
            )
        return total
    
    def _has_non_pawn_material(self, board: Board, color: chess.Color) -> bool:
        # Pieces other than pawns and the king: without them zugzwang is likely, so no null move
        return bool(board.occupied_co[color] & ~(board.pawns | board.kings))

    def _passed_pawn_bonus(self, board: Board) -> float:
        # White-positive bonus in pawns for passed pawns, halved when an enemy piece blocks the pawn
        total = 0.0
        for color in (chess.WHITE, chess.BLACK):
            step = 1 if color == chess.WHITE else -1
            enemy_pawns = board.pieces(chess.PAWN, not color)
            for square in board.pieces(chess.PAWN, color):
                file = chess.square_file(square)
                rank = chess.square_rank(square)
                relative = rank if color == chess.WHITE else 7 - rank
                bonus = self.PASSED_BONUS[relative]
                if bonus == 0.0:
                    continue
                passed = True
                for f in (file - 1, file, file + 1):
                    r = rank + step
                    while passed and 0 <= f <= 7 and 0 <= r <= 7:
                        if chess.square(f, r) in enemy_pawns:
                            passed = False
                        r += step
                if not passed:
                    continue
                blocker = board.piece_at(square + 8 * step)
                if blocker is not None and blocker.color != color:
                    bonus *= 0.5 # Blockade
                total += bonus if color == chess.WHITE else -bonus
        return total

    def _is_dangerous_pawn_push(self, board: Board, move: Move) -> bool:
        # A pawn move to the 7th rank (counted from the mover's side) or a promotion; call before pushing the move
        if board.piece_type_at(move.from_square) != chess.PAWN:
            return False
        rank = chess.square_rank(move.to_square)
        if board.turn == chess.BLACK:
            rank = 7 - rank
        return rank >= 6

    def _pawn_push_extension(self, board: Board, move: Move, ply: int) -> int:
        # Extra ply for the child node of this move (same ply limit as the check extension)
        if (
            self.use_pawn_push_extension
            and ply < self.MAX_EXTENSION_PLY
            and self._is_dangerous_pawn_push(board, move)
        ):
            return 1
        return 0
    
    def _lmr_reduction(self, board: Board, move: Move, index: int, depth: int, in_check: bool, extension: int, policy_rel: float | None = None) -> int:
        # Call before pushing the move. 0 = search at full depth.
        if depth < self.LMR_MIN_DEPTH or in_check or extension:
            return 0
        # Captures, promotions, checks and dangerous pawn pushes are never reduced
        if not self._is_quiet_move(board, move) or self._is_dangerous_pawn_push(board, move):
            return 0

        reduction = 0
        # Normal LMR: late moves in the order
        if self.use_lmr and index >= self.LMR_MIN_INDEX:
            reduction = 2 if (depth >= 6 and index >= 6) else 1
        # E3: the policy network finds this move unlikely; the first move (TT move) is never reduced
        if self.use_policy_lmr and policy_rel is not None and index >= 1 and policy_rel < self.POLICY_LOW_REL:
            reduction += 1
            self.policy_lmr_hits += 1
        return min(reduction, depth - 2)  # the child always keeps at least depth 1
    
    def _search_child(self, board: Board, depth: int, reduction: int, alpha: float, beta: float,
                      parent_max: bool, ply: int, first: bool) -> float:
        # Board already has the move pushed. depth = full child depth, reduction = LMR reduction (0 = none)
        child_max = not parent_max
        bound = alpha if parent_max else beta

        # First move, PVS off, or no finite bound yet: plain search (with LMR re-search as before)
        if not self.use_pvs or first or not math.isfinite(bound):
            value = self.alphabeta(board, depth - reduction, alpha, beta, child_max, ply + 1)
            if reduction:
                if (parent_max and value > alpha) or (not parent_max and value < beta):
                    # The reduced move surprised us: search it again at full depth
                    self.lmr_researches += 1
                    value = self.alphabeta(board, depth, alpha, beta, child_max, ply + 1)
                else:
                    self.lmr_reductions += 1
            return value

        # Narrow window: (alpha, alpha + margin) for MAX, (beta - margin, beta) for MIN
        if parent_max:
            low, high = alpha, min(beta, alpha + self.PVS_MARGIN)
        else:
            low, high = max(alpha, beta - self.PVS_MARGIN), beta

        value = self.alphabeta(board, depth - reduction, low, high, child_max, ply + 1)
        if reduction:
            if (parent_max and value > low) or (not parent_max and value < high):
                self.lmr_researches += 1
                value = self.alphabeta(board, depth, low, high, child_max, ply + 1)
            else:
                self.lmr_reductions += 1

        # The narrow window failed (MAX: high, MIN: low) but the move may still be inside the real window: full window
        if parent_max and high <= value < beta:
            self.pvs_researches += 1
            value = self.alphabeta(board, depth, alpha, beta, child_max, ply + 1)
        elif not parent_max and alpha < value <= low:
            self.pvs_researches += 1
            value = self.alphabeta(board, depth, alpha, beta, child_max, ply + 1)
        return value
    
    def _is_quiet_move(self, board: Board, move: Move) -> bool:
        return (
            not board.is_capture(move)
            and move.promotion is None
            and not board.gives_check(move)
        )

    def _record_quiet_cutoff(self, board: Board, move: Move, depth: int, ply: int):
        if not self._is_quiet_move(board, move):
            return

        killers = self.killer_moves.setdefault(ply, [])
        if move in killers:
            killers.remove(move)
        killers.insert(0, move)
        del killers[2:]

        history_key = (board.turn, move.from_square, move.to_square)
        self.history_scores[history_key] = (
            self.history_scores.get(history_key, 0) + depth * depth
        )

    def _count_cutoff(self, index: int):
        # index = place of the cut-off move in the ordered list; with a perfect order every cut-off is on move 0 (L8)
        self.cutoffs += 1
        if index == 0:
            self.first_move_cutoffs += 1
    
    def _tt_store_score(self, score: float, ply: int) -> float:
        # Mate scores depend on the ply: store them relative to this node, not to the root
        if score >= self.MATE_SCORE - 1000:
            return score + ply
        if score <= -self.MATE_SCORE + 1000:
            return score - ply
        return score

    def _tt_load_score(self, score: float, ply: int) -> float:
        if score >= self.MATE_SCORE - 1000:
            return score - ply
        if score <= -self.MATE_SCORE + 1000:
            return score + ply
        return score

    def _tt_store(self, key, depth: int, value: float, alpha_start: float, beta_start: float, best_move, ply: int):
        # value <= alpha: we only know "at most value" (upper bound), value >= beta: "at least value" (lower bound)
        if value <= alpha_start:
            flag = self.TT_UPPER
            best_move = None # A move that failed low says nothing about the best move
        elif value >= beta_start:
            flag = self.TT_LOWER
        else:
            flag = self.TT_EXACT

        old = self.tt.get(key)
        if old is None or depth >= old[0]:
            if len(self.tt) >= self.TT_MAX_SIZE:
                self.tt.clear()
            self.tt[key] = (depth, self._tt_store_score(value, ply), flag, best_move)

    def capture_score(self, board: Board, move: Move):
        captured_piece = board.piece_at(move.to_square)

        if board.is_en_passant(move):
            captured_piece = chess.Piece(chess.PAWN, not board.turn)

        if captured_piece is None:
            return 0

        attacking_piece = board.piece_at(move.from_square)

        captured_value = self.piece_values[captured_piece.piece_type]
        attacking_value = (self.piece_values[attacking_piece.piece_type] if attacking_piece else 0)

        score = captured_value *10 - attacking_value

        if move.promotion:
            score += self.piece_values[move.promotion]

        return score



    # ---------------------------------------
    # --- Classic minimax without pruning ---
    # ---------------------------------------

    # Only kept as reference: compare node count with alpha-beta in the report
    # Recursively simulates future moves to evaluate board positions
    def minimax(self, board : Board , depth : int, maximizing_player : bool):
        self.nodes += 1

        # If depth = empty or the game is over: give evaluation back
        if depth == 0 or board.is_game_over():
            return self.utility.board_value(board)

        # Player is maximizing player
        if maximizing_player:
            best_value = - float('inf')
            for move in list(board.legal_moves):
                # Play move
                board.push(move)
                # Calculate new value
                value = self.minimax(board, depth - 1, False)
                # Reverse move
                board.pop()
                # Evaluate values until the optimal move is determined
                best_value = max(value, best_value)
            return best_value

        # Player is minimizing player
        else:
            worst_value = float('inf')
            for move in list(board.legal_moves):
                # Play move
                board.push(move)
                # Evaluate recursively
                value = self.minimax(board, depth - 1, True)
                # Reverse move
                board.pop()
                # Evaluate values until the optimal move is determined
                worst_value = min(value, worst_value)
            return worst_value

    #-----------------------------------
    # --- Alpha-beta pruning version ---
    # ----------------------------------

    # TODO: Probe the transposition table at the start, store the result at the end
    # TODO: Later: late move reductions, extensions (check, singular) (lecture 8)
    def alphabeta(
        self,
        board: Board,
        depth: int,
        alpha: float,
        beta: float,
        maximizing_player: bool,
        ply: int = 0,
        allow_null: bool = True,
    ):
        self.nodes += 1 # Nodes expanded

        if self.nodes % 1024 == 0 and time.perf_counter() >= self.search_deadline:
            raise SearchTimeout()

        if board.is_checkmate():
            if board.turn == chess.WHITE:
                return -self.MATE_SCORE + ply
            return self.MATE_SCORE - ply

        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.is_seventyfive_moves()
            or board.is_repetition(3)
        ):
            return 0

        if board.is_check() and ply < self.MAX_EXTENSION_PLY:
            depth += 1

        if depth == 0:
            return self.quiescence(board, alpha, beta, ply, 0)

        # Transposition table: probe
        key = None
        tt_move = None
        if self.use_tt:
            key = hash(board._transposition_key())
            entry = self.tt.get(key)
            if entry is not None:
                tt_depth, tt_score, tt_flag, tt_move = entry
                if tt_depth >= depth: # Searched at least as deep as we need now
                    tt_score = self._tt_load_score(tt_score, ply)
                    if tt_flag == self.TT_EXACT:
                        self.tt_hits += 1
                        return tt_score
                    if tt_flag == self.TT_LOWER:
                        alpha = max(alpha, tt_score)
                    else:
                        beta = min(beta, tt_score)
                    if alpha >= beta:
                        self.tt_hits += 1
                        return tt_score
        alpha_start, beta_start = alpha, beta
        
        # Null-move pruning
        if (
            self.use_null_move
            and allow_null
            and depth >= self.NULL_MIN_DEPTH
            and not board.is_check()
            and self._has_non_pawn_material(board, board.turn)
        ):
            reduction = 3 if depth >= 6 else 2
            if maximizing_player and math.isfinite(beta):
                board.push(Move.null())
                try:
                    value = self.alphabeta(board, depth - 1 - reduction, beta - self.NULL_MARGIN, beta, False, ply + 1, False)
                finally:
                    board.pop()
                if value >= beta and abs(value) < self.MATE_SCORE - 1000:
                    self.null_cutoffs += 1
                    return beta
            elif not maximizing_player and math.isfinite(alpha):
                board.push(Move.null())
                try:
                    value = self.alphabeta(board, depth - 1 - reduction, alpha, alpha + self.NULL_MARGIN, True, ply + 1, False)
                finally:
                    board.pop()
                if value <= alpha and abs(value) < self.MATE_SCORE - 1000:
                    self.null_cutoffs += 1
                    return alpha

        # Use sorted order, the move from the table first
        ordered_moves = self.order_moves(board, ply, depth)
        policy_rel = self.policy_rel  # keep a local copy, the recursion overwrites self.policy_rel
        if tt_move is not None and tt_move in ordered_moves:
            ordered_moves.remove(tt_move)
            ordered_moves.insert(0, tt_move)
            
        in_check = board.is_check()

        # Player is maximizing player
        if maximizing_player:
            best_value = - float('inf')
            best_move = None
            for index, move in enumerate(ordered_moves):
                extension = self._pawn_push_extension(board, move, ply)
                reduction = self._lmr_reduction(board, move, index, depth, in_check, extension, policy_rel.get(move))
                board.push(move)
                try:
                    value = self._search_child(board, depth - 1 + extension, reduction, alpha, beta, True, ply, index == 0)
                finally:
                    board.pop()
                # (the rest stays unchanged: best_value, alpha, cut-off, break)
                # (the rest stays: best_value, alpha, cut-off, break)
                # Evaluate values until the optimal move is determined
                if value > best_value:
                    best_value = value
                    best_move = move
                # Evaluate if alpha is the highest value
                alpha = max(alpha, best_value)
                if alpha >= beta:
                    self._record_quiet_cutoff(board, move, depth, ply)
                    self._count_cutoff(index)
                    break # Prune: no value in searching any further
            if self.use_tt:
                self._tt_store(key, depth, best_value, alpha_start, beta_start, best_move, ply)
            return best_value

        # Player is minimizing player
        else:
            worst_value = float('inf')
            best_move = None
            for index, move in enumerate(ordered_moves):
                extension = self._pawn_push_extension(board, move, ply)
                reduction = self._lmr_reduction(board, move, index, depth, in_check, extension, policy_rel.get(move))
                board.push(move)
                try:
                    value = self._search_child(board, depth - 1 + extension, reduction, alpha, beta, False, ply, index == 0)
                finally:
                    board.pop()
                # (the rest stays unchanged: worst_value, beta, cut-off, break)
                # (the rest stays: worst_value, beta, cut-off, break)
                # Evaluate values until the optimal move is determined
                if value < worst_value:
                    worst_value = value
                    best_move = move
                # Evaluate if beta is the lowest value
                beta = min(beta, worst_value)
                if beta <= alpha:
                    self._record_quiet_cutoff(board, move, depth, ply)
                    self._count_cutoff(index)
                    break  # Prune: no value in searching any further
            if self.use_tt:
                self._tt_store(key, depth, worst_value, alpha_start, beta_start, best_move, ply)
            return worst_value

    # ---------------------------
    # --- Quiescence search ---
    # ---------------------------

    # Extends the search for captures and promotions to avoid evaluating a
    # position in the middle of a tactical exchange. Tactical moves are
    # ordered by the existing MVV-LVA-style capture score.
    def quiescence(self, board: Board, alpha: float, beta: float, ply: int = 0, qply: int = 0):
        self.nodes += 1

        if self.nodes % 1024 == 0 and time.perf_counter() >= self.search_deadline:
            raise SearchTimeout()

        if board.is_checkmate():
            if board.turn == chess.WHITE:
                return -self.MATE_SCORE + ply
            return self.MATE_SCORE - ply

        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.is_seventyfive_moves()
            or board.is_repetition(3)
        ):
            return 0

        in_check = board.is_check()

        if in_check:
            stand_pat = -float('inf') if board.turn == chess.WHITE else float('inf')
            tactical_moves = list(board.legal_moves)
        else:
            material = self._material(board)
            stand_pat = self.utility.board_value(board)
            stand_pat = max(material - self.STAND_PAT_MARGIN,
                            min(material + self.STAND_PAT_MARGIN, stand_pat))
            if self.use_passed_bonus:
                stand_pat += self._passed_pawn_bonus(board)

            if board.turn == chess.WHITE:
                if stand_pat >= beta:
                    return stand_pat
                alpha = max(alpha, stand_pat)
            else:
                if stand_pat <= alpha:
                    return stand_pat
                beta = min(beta, stand_pat)

            # Captures and promotions always; quiet checks and pawn pushes to the 7th rank only in the first quiescence ply
            tactical_moves = [
                move for move in board.legal_moves
                if board.is_capture(move)
                or move.promotion
                or (
                    qply == 0
                    and (
                        board.gives_check(move)
                        or (self.use_pawn_push_extension and self._is_dangerous_pawn_push(board, move))
                    )
                )
            ]

        # Captures/promotions first (MVV-LVA), quiet checks after them
        tactical_moves.sort(
            key=lambda move: (
                board.is_capture(move) or move.promotion is not None,
                self.capture_score(board, move),
            ),
            reverse=True,
        )

        if board.turn == chess.WHITE:
            best_value = stand_pat

            for move in tactical_moves:
                board.push(move)
                try:
                    value = self.quiescence(board, alpha, beta, ply + 1, qply + 1)
                finally:
                    board.pop()

                best_value = max(best_value, value)
                alpha = max(alpha, best_value)

                if alpha >= beta:
                    break

            return best_value

        worst_value = stand_pat

        for move in tactical_moves:
            board.push(move)
            try:
                value = self.quiescence(board, alpha, beta, ply + 1, qply + 1)
            finally:
                board.pop()

            worst_value = min(worst_value, value)
            beta = min(beta, worst_value)

            if beta <= alpha:
                break

        return worst_value

    # ----------------------
    # --- Move Selection ---
    # ----------------------

    # Chooses the best move with iterative deepening and alpha-beta pruning.
    # Search time comes from movetime, the remaining clock and increment,
    # or the configured fallback time limit.
    # Each completed iteration stores its depth, principal move, score, node count and time.
    # The search checks its deadline at the root and every 1024 nodes.
    # TODO: Later: opening book (chess.polyglot) and endgame tablebases (chess.syzygy)
    def _uci_score(self, score: float) -> str:
        # Checkmate scores are encoded as MATE_SCORE minus the ply distance.
        if abs(score) >= self.MATE_SCORE - 1000:
            mate_plies = int(self.MATE_SCORE - abs(score))
            mate_moves = max(1, (mate_plies + 1) // 2)
            sign = 1 if score > 0 else -1
            return f"score mate {sign * mate_moves}"

        return f"score cp {int(score * 100)}"

    def _pick_with_variation(self, scores: dict[Move, float], maximizing_player: bool, window: float, temperature: float = 0.05) -> Move:
        # scores: white-positive root scores of the last finished depth; moves outside the window only have a bound and drop out
        sign = 1 if maximizing_player else -1
        best_move = max(scores, key=lambda move: sign * scores[move])
        best = sign * scores[best_move]
        # Never gamble in lost, won or mating positions
        if abs(best) > 0.6:
            return best_move
        pool = [(move, sign * value - best) for move, value in scores.items() if sign * value >= best - window]
        weights = [math.exp(diff / temperature) for _, diff in pool]
        return self.rng.choices([move for move, _ in pool], weights)[0]

    def calculate_move(self, board: Board, constraints: dict[str, int] = {}) -> Move | None:
        # Phase 5: two times instead of one
        # budget  = the normal time for this move (what the search used before Phase 5)
        # maximum = hard deadline, the search is aborted there; the controller may think up to here
        if 'movetime' in constraints:
            budget = constraints['movetime'] / 1000
            maximum = budget # The GUI asks for exactly this time, no thinking longer
        else:
            own_time_key = 'wtime' if board.turn == chess.WHITE else 'btime'
            own_increment_key = 'winc' if board.turn == chess.WHITE else 'binc'
            own_time = constraints.get(own_time_key)
            own_increment = constraints.get(own_increment_key, 0)

            if own_time is not None:
                moves_to_go = constraints.get('movestogo', 40)
                moves_to_go = moves_to_go if moves_to_go > 0 else 40
                budget = min(
                    self.time_limit_move,
                    (own_time / 1000) / moves_to_go + (own_increment / 1000) * 0.8,
                )
                # Never more than a fifth of the clock on one move, so we can't lose on time
                maximum = min(self.max_factor * budget, (own_time / 1000) / 5)
                budget = min(budget, maximum)
            else:
                budget = self.time_limit_move
                maximum = self.max_factor * budget

        budget = max(0.05, budget)
        maximum = max(budget, maximum)
        search_started = time.perf_counter()
        self.search_deadline = search_started + maximum

        self.nodes = 0 # Reset at the start of every move
        self.cutoffs = 0
        self.first_move_cutoffs = 0
        self.iteration_results.clear() # Reset at the start of every move
        self.killer_moves.clear()
        self.tt.clear() # One table per move; it still works across the iterations of this move
        self.tt_hits = 0
        self.lmr_reductions = 0
        self.lmr_researches = 0
        self.history_scores.clear()
        self.null_cutoffs = 0
        self.policy_lmr_hits = 0
        self.pvs_researches = 0

        search_board = board.copy(stack=True)
        maximizing_player = True if board.turn == chess.WHITE else False
        depth_limit = constraints.get('depth', self.depth)

        # Opening variation: window > 0 means the root searches every move with a window that is `window` wider
        window = self.root_random_margin if len(board.move_stack) < self.root_random_until_ply else 0.0
        last_scores: dict[Move, float] = {}

        ordered_moves = self.order_moves(search_board)
        if not ordered_moves:
            return None  # No legal moves available

        last_best_move = ordered_moves[0]

        depth = 1
        while depth_limit is None or depth <= depth_limit:
            iteration_moves = ordered_moves.copy()
            if last_best_move in iteration_moves:
                iteration_moves.remove(last_best_move)
                iteration_moves.insert(0, last_best_move)
            
            iteration_best_move = None
            iteration_best_value = -float('inf') if maximizing_player else float('inf')
            alpha = -float('inf')
            beta = float('inf')
            nodes_before_iteration = self.nodes
            iteration_started = time.perf_counter()
            iteration_completed = False
            scores: dict[Move, float] = {}
            
            try:
                for move in iteration_moves:
                    if time.perf_counter() >= self.search_deadline:
                        raise SearchTimeout()

                    # Pawn push to the 7th rank / promotion: search one ply deeper
                    extension = self._pawn_push_extension(search_board, move, 0)

                    # Moves within `window` of the best get an exact score; worse moves are still cut off quickly
                    low = alpha - window if maximizing_player else alpha
                    high = beta + window if not maximizing_player else beta
                
                    search_board.push(move)
                    try:
                        value = self.alphabeta(
                            search_board,
                            depth - 1 + extension,
                            low,
                            high,
                            not maximizing_player,
                            ply=1,
                        )
                    finally:
                        search_board.pop()

                    scores[move] = value
                    
                    if maximizing_player:
                        if value > iteration_best_value:
                            iteration_best_value = value
                            iteration_best_move = move
                        alpha = max(alpha, iteration_best_value)
                    else:
                        if value < iteration_best_value:
                            iteration_best_value = value
                            iteration_best_move = move
                        beta = min(beta, iteration_best_value)

                iteration_completed = True
                last_scores = scores
                        
            except SearchTimeout:
                break

            if not iteration_completed or iteration_best_move is None:
                break

            last_best_move = iteration_best_move
            iteration_nodes = self.nodes - nodes_before_iteration
            iteration_time = time.perf_counter() - iteration_started
            self.iteration_results.append((depth, iteration_best_move, iteration_best_value, iteration_nodes, iteration_time))
            
            score = iteration_best_value if maximizing_player else -iteration_best_value
            elapsed_ms = int((time.perf_counter() - search_started) * 1000)
            print(
                f"info depth {depth} {self._uci_score(score)} "
                f"nodes {self.nodes} time {elapsed_ms} pv {last_best_move.uci()}",
                flush=True,
            )
            depth += 1

            # Phase 5: play now or one ply deeper? (default: always deeper, the deadline stops the search)
            if not self.should_continue(search_board, time.perf_counter() - search_started, budget, maximum):
                break

        # Opening variation: pick among the near-equal moves of the last finished depth
        if window > 0 and last_scores and last_best_move in last_scores:
            return self._pick_with_variation(last_scores, maximizing_player, window)
        return last_best_move

    def should_continue(self, board: Board, elapsed: float, budget: float, maximum: float) -> bool:
        # Called after every finished depth, iteration_results holds all finished depths of this move
        if self.controller is None:
            return True
        return self.controller.should_continue(board, self.iteration_results, elapsed, budget, maximum)
        
