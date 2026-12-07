
import random
import torch
import torch.nn as nn


# ==================================================
# SETTINGS
# ==================================================

BOARD_SIZE = 10
WIN_LENGTH = 5

MODEL_FILE = "model_goat.pth"

NAME = "MGBot"

SEARCH_DEPTH = 2
MAX_SEARCH_MOVES = 14

# How much better a flip must be than a placement.
FLIP_ADVANTAGE = 1200

# Avoid unnecessary flips early in the game.
EARLY_GAME_LIMIT = 12

# Additional resource preservation cost.
FLIP_RESOURCE_COST = 350

DEVICE = torch.device("cpu")


# ==================================================
# NEURAL NETWORK
# ==================================================

class FlipNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(102, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 100)
        )

    def forward(self, x):
        return self.net(x)


def load_model():

    try:
        model = FlipNet()

        state = torch.load(
            MODEL_FILE,
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(state)

        model.eval()

        print("GOAT neural network loaded.")

        return model

    except Exception as error:

        print("Neural network unavailable:", error)

        return None


MODEL = load_model()


# ==================================================
# COLORS
# ==================================================

def get_opponent(color):
    return "B" if color == "R" else "R"


# ==================================================
# BOARD HELPERS
# ==================================================

def count_pieces(board):

    return sum(
        1
        for row in board
        for cell in row
        if cell != "."
    )


def count_color(board, color):

    return sum(
        row.count(color)
        for row in board
    )


# ==================================================
# LEGAL MOVES
# ==================================================

def get_legal_moves(board, color, flips):

    opponent = get_opponent(color)

    moves = []

    for r in range(10):
        for c in range(10):

            if board[r][c] == ".":
                moves.append(("place", r, c))

            elif board[r][c] == opponent and flips > 0:
                moves.append(("flip", r, c))

    return moves


# ==================================================
# SIMULATION
# ==================================================

def simulate_move(board, move, color):

    action, r, c = move

    new_board = [
        row[:]
        for row in board
    ]

    if action == "place":

        if new_board[r][c] != ".":
            return None

        new_board[r][c] = color

    elif action == "flip":

        if new_board[r][c] != get_opponent(color):
            return None

        new_board[r][c] = color

    else:

        return None

    return new_board


def remaining_flips(flips, move):

    if move[0] == "flip":
        return flips - 1

    return flips


# ==================================================
# WIN DETECTION
# ==================================================

DIRECTIONS = [
    (0, 1),
    (1, 0),
    (1, 1),
    (1, -1)
]


def has_five(board, color):

    for r in range(10):
        for c in range(10):

            if board[r][c] != color:
                continue

            for dr, dc in DIRECTIONS:

                count = 1

                for i in range(1, 5):

                    nr = r + i * dr
                    nc = c + i * dc

                    if (
                        0 <= nr < 10
                        and 0 <= nc < 10
                        and board[nr][nc] == color
                    ):

                        count += 1

                    else:

                        break

                if count >= 5:
                    return True

    return False


# ==================================================
# BOARD EVALUATION
# ==================================================

def evaluate_board(board, color):

    opponent = get_opponent(color)

    score = 0

    weights = {
        1: 5,
        2: 50,
        3: 500,
        4: 6000,
        5: 1000000
    }

    for r in range(10):
        for c in range(10):

            for dr, dc in DIRECTIONS:

                er = r + 4 * dr
                ec = c + 4 * dc

                if not (
                    0 <= er < 10
                    and 0 <= ec < 10
                ):
                    continue

                window = [
                    board[r + i * dr][c + i * dc]
                    for i in range(5)
                ]

                mine = window.count(color)
                theirs = window.count(opponent)
                empty = window.count(".")

                if mine and theirs:
                    continue

                if mine:
                    score += weights[mine]

                if theirs:
                    score -= int(weights[theirs] * 1.15)

    # Center preference.

    for r in range(10):
        for c in range(10):

            value = max(
                0,
                10 - abs(r - 4.5) - abs(c - 4.5)
            )

            if board[r][c] == color:
                score += int(value)

            elif board[r][c] == opponent:
                score -= int(value)

    return score


# ==================================================
# WINNING MOVES
# ==================================================

def get_winning_moves(board, color, flips):

    moves = get_legal_moves(
        board,
        color,
        flips
    )

    wins = []

    for move in moves:

        test = simulate_move(
            board,
            move,
            color
        )

        if test is not None and has_five(test, color):
            wins.append(move)

    return wins


# ==================================================
# NEURAL NETWORK INPUT
# ==================================================

def encode_board(
    board,
    color,
    my_flips,
    opponent_flips
):

    opponent = get_opponent(color)

    values = []

    for r in range(10):
        for c in range(10):

            if board[r][c] == color:
                values.append(1.0)

            elif board[r][c] == opponent:
                values.append(-1.0)

            else:
                values.append(0.0)

    values.append(my_flips / 3.0)
    values.append(opponent_flips / 3.0)

    return torch.tensor(
        values,
        dtype=torch.float32
    )


# ==================================================
# NEURAL NETWORK SCORES
# ==================================================

def get_model_scores(
    board,
    color,
    my_flips,
    opponent_flips
):

    if MODEL is None:
        return None

    try:

        x = encode_board(
            board,
            color,
            my_flips,
            opponent_flips
        )

        with torch.no_grad():

            scores = MODEL(
                x.unsqueeze(0)
            )[0]

        return scores.tolist()

    except Exception:

        return None


# ==================================================
# FLIP EVALUATION
# ==================================================

def evaluate_flip_value(
    board,
    move,
    color,
    my_flips,
    opponent_flips
):

    test = simulate_move(
        board,
        move,
        color
    )

    if test is None:
        return float("-inf")

    opponent = get_opponent(color)

    # Immediate winning flip.

    if has_five(test, color):
        return 10000000

    base_score = evaluate_board(
        board,
        color
    )

    new_score = evaluate_board(
        test,
        color
    )

    improvement = new_score - base_score

    # Tactical threat reduction.

    threats_before = get_winning_moves(
        board,
        opponent,
        opponent_flips
    )

    threats_after = get_winning_moves(
        test,
        opponent,
        opponent_flips
    )

    threat_bonus = (
        len(threats_before) - len(threats_after)
    ) * 50000

    # Preserve the limited flip resource.

    resource_cost = (
        FLIP_RESOURCE_COST
        + my_flips * 250
    )

    return (
        improvement
        + threat_bonus
        - resource_cost
    )


# ==================================================
# MOVE ORDERING
# ==================================================

def ordered_moves(
    board,
    color,
    flips,
    opponent_flips,
    model_scores=None
):

    moves = get_legal_moves(
        board,
        color,
        flips
    )

    scored = []

    for move in moves:

        test = simulate_move(
            board,
            move,
            color
        )

        if test is None:
            continue

        if has_five(test, color):
            return [move]

        score = evaluate_board(
            test,
            color
        )

        if move[0] == "flip":

            score -= (
                FLIP_RESOURCE_COST
                + flips * 250
            )

        if model_scores is not None:

            index = move[1] * 10 + move[2]

            score += model_scores[index] * 0.1

        scored.append((score, move))

    scored.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return [
        item[1]
        for item in scored[:MAX_SEARCH_MOVES]
    ]


# ==================================================
# NEGAMAX + ALPHA BETA
# ==================================================

def negamax(
    board,
    color,
    my_flips,
    opponent_flips,
    depth,
    alpha,
    beta
):

    opponent = get_opponent(color)

    if has_five(board, opponent):
        return -10000000

    if has_five(board, color):
        return 10000000

    if depth <= 0:

        return evaluate_board(
            board,
            color
        )

    moves = ordered_moves(
        board,
        color,
        my_flips,
        opponent_flips
    )

    if not moves:

        return evaluate_board(
            board,
            color
        )

    best = float("-inf")

    for move in moves:

        test = simulate_move(
            board,
            move,
            color
        )

        if test is None:
            continue

        next_my_flips = remaining_flips(
            my_flips,
            move
        )

        value = -negamax(
            test,
            opponent,
            opponent_flips,
            next_my_flips,
            depth - 1,
            -beta,
            -alpha
        )

        best = max(
            best,
            value
        )

        alpha = max(
            alpha,
            value
        )

        if alpha >= beta:
            break

    return best


# ==================================================
# MAIN MOVE
# ==================================================

def next_move(
    board,
    my_color,
    my_flips,
    opponent_flips
):

    opponent = get_opponent(my_color)

    legal = get_legal_moves(
        board,
        my_color,
        my_flips
    )

    if not legal:
        return None

    placements = [
        move
        for move in legal
        if move[0] == "place"
    ]

    flips = [
        move
        for move in legal
        if move[0] == "flip"
    ]

    # --------------------------------------------------
    # 1. Immediate win.
    # --------------------------------------------------

    for move in legal:

        test = simulate_move(
            board,
            move,
            my_color
        )

        if test is not None and has_five(test, my_color):
            return move

    # --------------------------------------------------
    # 2. Detect opponent threats.
    # --------------------------------------------------

    threats = get_winning_moves(
        board,
        opponent,
        opponent_flips
    )

    # --------------------------------------------------
    # 3. Find best placement.
    # --------------------------------------------------

    base_score = evaluate_board(
        board,
        my_color
    )

    best_placement = None
    best_placement_score = float("-inf")

    for move in placements:

        test = simulate_move(
            board,
            move,
            my_color
        )

        if test is None:
            continue

        score = (
            evaluate_board(test, my_color)
            - base_score
        )

        if threats:

            threats_after = get_winning_moves(
                test,
                opponent,
                opponent_flips
            )

            if not threats_after:
                score += 100000

            else:
                score -= len(threats_after) * 20000

        if score > best_placement_score:

            best_placement_score = score
            best_placement = move

    # --------------------------------------------------
    # 4. No placement available.
    # --------------------------------------------------

    if best_placement is None:

        if flips:
            return random.choice(flips)

        return None

    # --------------------------------------------------
    # 5. Evaluate flips.
    # --------------------------------------------------

    occupied = count_pieces(board)

    early_game = occupied < EARLY_GAME_LIMIT

    best_flip = None
    best_flip_score = float("-inf")

    for move in flips:

        flip_score = evaluate_flip_value(
            board,
            move,
            my_color,
            my_flips,
            opponent_flips
        )

        test = simulate_move(
            board,
            move,
            my_color
        )

        if test is None:
            continue

        threats_after = get_winning_moves(
            test,
            opponent,
            opponent_flips
        )

        tactical_block = (
            bool(threats)
            and not threats_after
        )

        # Avoid unnecessary early flips.

        if early_game and not tactical_block:
            continue

        if flip_score > best_flip_score:

            best_flip_score = flip_score
            best_flip = move

    # --------------------------------------------------
    # 6. Flip only when genuinely better.
    # --------------------------------------------------

    if best_flip is not None:

        if best_flip_score > (
            best_placement_score + FLIP_ADVANTAGE
        ):

            return best_flip

    # --------------------------------------------------
    # 7. Preserve flip resources.
    # --------------------------------------------------

    return best_placement
