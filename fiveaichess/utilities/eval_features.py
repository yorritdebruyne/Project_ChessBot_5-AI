import chess
import numpy as np

from chess import Board


"""
eval_features
-------------
Features of the tunable handcrafted evaluation (Phase 6), from the perspective of the side to move.
Every feature is "own minus opponent", e.g. pawn = own pawns - opponent pawns, so the evaluation
eval = sum_k w_k * feature_k is linear in the weights and tuning the weights is logistic regression (L4).
Only the pieces are used (no move number, no castling rights): the Lichess shards only store 12 bitboards.

Same planes as encoding.py: plane 0-5 = own P, N, B, R, Q, K, plane 6-11 = opponent, mirrored so the side to move
always plays "up" (own pawns start on rank 2). The opponent's features are computed with the same code
on the vertically flipped board, so both sides are measured in exactly the same way.

The same functions work on Python ints (one board, the engine) and on numpy uint64 arrays (a whole batch, the tuning):
only shifts, &, |, ^ and a popcount are used. So the engine and nn/tune_eval.py always compute the same features.

Game phase from the remaining material (knight/bishop = 1, rook = 2, queen = 4, max 24):
24 = all pieces on the board (middlegame), 0 = only kings and pawns (endgame).
The tuned weights have a middlegame and an endgame value, blended by the phase (tapered evaluation).
"""

FEATURES = [
    "pawn", "knight", "bishop", "rook", "queen",
    "bishop_pair",
    "mobility_knight", "mobility_bishop", "mobility_rook", "mobility_queen",
    "king_shield", "king_open_files",
    "doubled_pawns", "isolated_pawns", "protected_pawns",
    "passed_rank2", "passed_rank3", "passed_rank4", "passed_rank5", "passed_rank6", "passed_rank7",
    "rook_open_file", "rook_half_open_file",
    "king_zone_attacked",
    "tempo",
]

# Phase points per piece type (pawn and king count 0), 24 = start position
PHASE_POINTS = [0, 1, 1, 2, 4, 0]
MAX_PHASE = 24

FULL = (1 << 64) - 1
FILE_A = 0x0101010101010101
FILE_H = FILE_A << 7
NOT_FILE_A = FULL ^ FILE_A
NOT_FILE_H = FULL ^ FILE_H
NOT_FILE_AB = FULL ^ (FILE_A | FILE_A << 1)
NOT_FILE_GH = FULL ^ (FILE_H | FILE_H >> 1)
RANKS = [0xFF << (8 * rank) for rank in range(8)]


def popcount(x):
    # Number of ones: int.bit_count() for one board, np.bitwise_count for a batch (numpy >= 2.0)
    if isinstance(x, int):
        return x.bit_count()
    return np.bitwise_count(x).astype(np.int64)


def flip(x):
    # Mirror vertically (rank 1 <-> rank 8) = reverse the 8 bytes, same as chess.flip_vertical
    if isinstance(x, int):
        return int.from_bytes(x.to_bytes(8, "little"), "big")
    return x.byteswap()


# One step in a direction, squares that fall off the board disappear
# & FULL keeps Python ints at 64 bits (numpy uint64 drops the bits by itself)
def north(x):
    return (x << 8) & FULL

def south(x):
    return x >> 8

def east(x):
    return ((x & NOT_FILE_H) << 1) & FULL

def west(x):
    return (x & NOT_FILE_A) >> 1

def north_east(x):
    return north(east(x))

def north_west(x):
    return north(west(x))

def south_east(x):
    return south(east(x))

def south_west(x):
    return south(west(x))


def north_fill(x):
    # Every square on or in front of a piece (towards rank 8)
    # x = x | ... instead of |= : on a numpy array |= would change the caller's bitboard
    x = x | ((x << 8) & FULL)
    x = x | ((x << 16) & FULL)
    x = x | ((x << 32) & FULL)
    return x


def south_fill(x):
    # Every square on or behind a piece (towards rank 1)
    x = x | (x >> 8)
    x = x | (x >> 16)
    x = x | (x >> 32)
    return x


def file_fill(x):
    # The whole file of every piece
    return north_fill(x) | south_fill(x)


def knight_attacks(knights):
    # All knight jumps at once: 1 file + 2 ranks or 2 files + 1 rank, masks remove the jumps over the edge
    one = ((knights >> 1) & NOT_FILE_H) | (((knights << 1) & FULL) & NOT_FILE_A)
    two = ((knights >> 2) & NOT_FILE_GH) | (((knights << 2) & FULL) & NOT_FILE_AB)
    return (((one << 16) & FULL) | (one >> 16) | ((two << 8) & FULL) | (two >> 8))


def king_attacks(king):
    # The 8 squares around the king
    row = king | east(king) | west(king)
    return (row | north(row) | south(row)) ^ king


def slide(pieces, empty, step):
    # Ray in one direction until the first piece (that square is attacked too)
    # 6 steps through empty squares + 1 last step = the 7 squares of the longest ray
    flood = pieces
    for _ in range(6):
        flood = flood | (step(flood) & empty)
    return step(flood)


DIAGONAL = (north_east, north_west, south_east, south_west)
STRAIGHT = (north, south, east, west)


def slide_all(pieces, empty, directions):
    attacks = 0
    for step in directions:
        attacks = attacks | slide(pieces, empty, step)
    return attacks


def _side(own, opp):
    """
    Features of one side in its own frame (own pawns move up), without king_zone_attacked and tempo.

    Also returns the squares this side attacks and the ring around its king,
    king_zone_attacked needs those of both sides.
    """
    pawns, knights, bishops, rooks, queens, king = own
    opp_pawns = opp[0]

    own_occupied = pawns | knights | bishops | rooks | queens | king
    occupied = own_occupied | opp[0] | opp[1] | opp[2] | opp[3] | opp[4] | opp[5]
    empty = FULL ^ occupied

    # Attacked squares per piece type, all pieces of a type at once (union, not the sum per piece)
    pawn_attacks = north_east(pawns) | north_west(pawns)
    knight_att = knight_attacks(knights)
    bishop_att = slide_all(bishops, empty, DIAGONAL)
    rook_att = slide_all(rooks, empty, STRAIGHT)
    queen_att = slide_all(queens, empty, DIAGONAL) | slide_all(queens, empty, STRAIGHT)

    # Mobility counts safe squares: not occupied by an own piece and not attacked by an enemy pawn
    # Why: a square an enemy pawn attacks can't really be used by a piece
    opp_pawn_attacks = south_east(opp_pawns) | south_west(opp_pawns)
    safe = FULL ^ (own_occupied | opp_pawn_attacks)

    # Pawn shield: own pawns on the 2 ranks in front of the king, on the king file and the files next to it
    king_row = king | east(king) | west(king)
    shield_zone = north(king_row) | north(north(king_row))
    own_files = file_fill(pawns)
    # Open files at the king: files around the king without an own pawn (8 squares per file)
    king_open = popcount(file_fill(king_row) & (FULL ^ own_files)) // 8

    # Doubled: pawns with an own pawn behind them on the same file (2 pawns on a file = 1 doubled)
    doubled = pawns & north_fill(north(pawns))
    # Isolated: no own pawns on the files next to it
    isolated = pawns & (FULL ^ (east(own_files) | west(own_files)))
    # Protected: defended by an own pawn
    protected = pawns & pawn_attacks
    # Passed: no enemy pawn in front of it on the same file or the files next to it
    # Enemy pawns move down, the squares below them (and next to those) are blocked
    enemy_span = south_fill(south(opp_pawns))
    passed = pawns & (FULL ^ (enemy_span | east(enemy_span) | west(enemy_span)))

    # Rooks on an open file (no pawns at all) or a half-open file (only enemy pawns)
    pawn_files = own_files | file_fill(opp_pawns)
    rook_open = rooks & (FULL ^ pawn_files)
    rook_half_open = rooks & (FULL ^ own_files) & pawn_files

    values = [
        popcount(pawns), popcount(knights), popcount(bishops), popcount(rooks), popcount(queens),
        (popcount(bishops) >= 2) * 1,
        popcount(knight_att & safe), popcount(bishop_att & safe), popcount(rook_att & safe), popcount(queen_att & safe),
        popcount(pawns & shield_zone), king_open,
        popcount(doubled), popcount(isolated), popcount(protected),
    ]
    # Passed pawns per rank (rank 2 to rank 7): a passed pawn is worth more the closer it is to promotion
    values += [popcount(passed & RANKS[rank]) for rank in range(1, 7)]
    values += [popcount(rook_open), popcount(rook_half_open)]

    attacks = pawn_attacks | knight_att | bishop_att | rook_att | queen_att
    king_ring = king_attacks(king) | king
    return values, attacks, king_ring


def features_from_planes(planes):
    """
    planes: the 12 bitboards of pack() (Python ints or numpy uint64 arrays).

    Returns (list with one value per name in FEATURES, phase between 0 and MAX_PHASE).
    """
    own = list(planes[0:6])
    opp = list(planes[6:12])

    # The opponent is measured with the same code on the flipped board (its pawns then also move up)
    own_values, own_attacks, own_ring = _side(own, opp)
    opp_values, opp_attacks, opp_ring = _side([flip(b) for b in opp], [flip(b) for b in own])

    # King zone attacked: squares around the king that enemy pieces attack (flip back to the same frame first)
    own_values.append(popcount(own_ring & flip(opp_attacks)))
    opp_values.append(popcount(opp_ring & flip(own_attacks)))

    values = [own_value - opp_value for own_value, opp_value in zip(own_values, opp_values)]
    # Tempo: the side to move is always "own", so a constant feature (its weight = the bonus for being on move)
    values.append(values[0] * 0 + 1)

    # Phase from the remaining material of both sides, capped at 24 (more is possible after a promotion)
    phase = 0
    for piece_type in range(6):
        if PHASE_POINTS[piece_type]:
            phase = phase + PHASE_POINTS[piece_type] * (popcount(own[piece_type]) + popcount(opp[piece_type]))
    phase = np.minimum(phase, MAX_PHASE) if isinstance(phase, np.ndarray) else min(phase, MAX_PHASE)
    return values, phase


def board_planes(board: Board):
    # Same 12 bitboards as pack() in encoding.py, but as Python ints (faster for one board than numpy)
    player_color = board.turn
    planes = []
    for color in (player_color, not player_color):
        for piece_type in range(chess.PAWN, chess.KING + 1):
            bitboard = int(board.pieces_mask(piece_type, color))
            # Black to move: mirror the board vertically (rank 8 <-> rank 1)
            if player_color == chess.BLACK:
                bitboard = chess.flip_vertical(bitboard)
            planes.append(bitboard)
    return planes


def board_features(board: Board):
    # One board (the engine): features as a list of ints + phase
    return features_from_planes(board_planes(board))


def batch_features(bitboards: np.ndarray, chunk: int = 200_000):
    """
    bitboards: (N, 12) uint64 from the shards.

    Returns features (N, len(FEATURES)) float32 and phase (N,) float32 between 0 and 1.
    In chunks so the temporary arrays stay small (~20 arrays of chunk x 8 bytes per side).
    """
    n = len(bitboards)
    features = np.empty((n, len(FEATURES)), dtype=np.float32)
    phase = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk):
        block = bitboards[start:start + chunk]
        planes = [np.ascontiguousarray(block[:, plane]) for plane in range(12)]
        values, block_phase = features_from_planes(planes)
        features[start:start + chunk] = np.stack(values, axis=1)
        phase[start:start + chunk] = block_phase / MAX_PHASE
    return features, phase


def batch_pst(bitboards: np.ndarray) -> np.ndarray:
    """
    Piece-square features for the full-table version: (N, 384) int8 with values -1, 0 or 1.

    feature[piece * 64 + square] = own piece on that square - opponent piece on that square (both in their own frame),
    so one table per piece type works for both sides.
    """
    own = bitboards[:, 0:6]
    opp = bitboards[:, 6:12].byteswap()
    own_bits = np.unpackbits(np.ascontiguousarray(own).view(np.uint8), axis=1, bitorder="little")
    opp_bits = np.unpackbits(np.ascontiguousarray(opp).view(np.uint8), axis=1, bitorder="little")
    return own_bits.astype(np.int8) - opp_bits.astype(np.int8)


if __name__ == "__main__":
    from fiveaichess.utilities.encoding import pack

    # Test 1: start position is symmetric, so every feature is 0 except tempo, phase = 24
    values, phase = board_features(Board())
    print(dict(zip(FEATURES, values)), "phase", phase)
    assert values[:-1] == [0] * (len(FEATURES) - 1) and values[-1] == 1 and phase == 24

    # Test 2: one white passed pawn on e6 against a lone king (white to move)
    values, phase = board_features(Board("4k3/8/4P3/8/8/8/8/4K3 w - - 0 1"))
    named = dict(zip(FEATURES, values))
    assert named["pawn"] == 1 and named["passed_rank6"] == 1 and named["isolated_pawns"] == 1 and phase == 0
    # Same position with black to move: everything from black's view, so the pawn counts -1
    values, _ = board_features(Board("4k3/8/4P3/8/8/8/8/4K3 b - - 0 1"))
    named = dict(zip(FEATURES, values))
    assert named["pawn"] == -1 and named["passed_rank6"] == -1

    # Test 3: doubled pawns on the c-file, rook on the open d-file, knight on c3 (white to move)
    values, _ = board_features(Board("4k3/pp6/8/8/2P5/2N5/2P5/3RK3 w - - 0 1"))
    named = dict(zip(FEATURES, values))
    print(named)
    assert named["doubled_pawns"] == 1 and named["rook_open_file"] == 1 and named["knight"] == 1

    # Test 4: board_planes must give the same planes as pack(), the network encoding
    board = Board("r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3")
    assert board_planes(board) == [int(b) for b in pack(board)]

    # Test 5: a position and its colour-mirrored version must give the same features
    assert board_features(board) == board_features(board.mirror())

    # Test 6: the batch version (numpy, tuning) must give exactly the same as the one-board version (engine)
    # on random positions from random games
    rng = np.random.default_rng(0)
    boards = []
    for _ in range(300):
        board = Board()
        for _ in range(int(rng.integers(0, 120))):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(moves[int(rng.integers(len(moves)))])
        boards.append(board)
    batch, batch_phase = batch_features(np.stack([pack(board) for board in boards]))
    for i, board in enumerate(boards):
        values, phase = board_features(board)
        assert np.array_equal(batch[i], np.array(values, dtype=np.float32)), board.fen()
        assert batch_phase[i] == np.float32(phase / MAX_PHASE)

    print("eval_features test OK")
