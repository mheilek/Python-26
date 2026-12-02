import os

import torch
import torch.nn as nn


NAME = "Flip Neural Network - Tactical"

BOARD_SIZE = 10
WIN_LENGTH = 5
INPUT_SIZE = 102
OUTPUT_SIZE = 100
MAX_FLIPS = 3

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "flip_model.pth"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FlipNet(nn.Module):
    """Stejná architektura jako při trénování modelu."""

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(INPUT_SIZE, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, OUTPUT_SIZE)
        )

    def forward(self, x):
        return self.network(x)


# Načtení natrénovaného modelu
model = FlipNet().to(DEVICE)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model nebyl nalezen: {MODEL_PATH}")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

if checkpoint.get("input_size") != INPUT_SIZE:
    raise ValueError("Nesouhlasí input_size modelu!")

if checkpoint.get("board_size") != BOARD_SIZE:
    raise ValueError("Nesouhlasí board_size modelu!")

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


def other(player):
    return "B" if player == "R" else "R"


def copy_board(board):
    return [row[:] for row in board]


def encode_state(board, player, my_flips, opponent_flips):
    opponent = other(player)
    state = []

    for row in board:
        if len(row) != BOARD_SIZE:
            raise ValueError("Herní deska nemá správnou šířku.")

        for cell in row:
            if cell == ".":
                state.append(0.0)
            elif cell == player:
                state.append(1.0)
            elif cell == opponent:
                state.append(-1.0)
            else:
                raise ValueError(f"Neznámá hodnota na desce: {cell}")

    # Stejné pořadí a normalizace jako při trénování.
    state.append(my_flips / float(MAX_FLIPS))
    state.append(opponent_flips / float(MAX_FLIPS))

    return state


def has_five(board, player):
    """Vrátí True, pokud má hráč alespoň pět kamenů v řadě."""
    directions = (
        (1, 0),
        (0, 1),
        (1, 1),
        (1, -1)
    )

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            if board[row][col] != player:
                continue

            for dr, dc in directions:
                end_row = row + (WIN_LENGTH - 1) * dr
                end_col = col + (WIN_LENGTH - 1) * dc

                if not (
                    0 <= end_row < BOARD_SIZE
                    and 0 <= end_col < BOARD_SIZE
                ):
                    continue

                if all(
                    board[row + i * dr][col + i * dc] == player
                    for i in range(WIN_LENGTH)
                ):
                    return True

    return False


def has_five_through(board, player, row, col):
    """Rychlá kontrola pěti v řadě přes právě změněné políčko."""
    if board[row][col] != player:
        return False

    for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
        count = 1

        for sign in (-1, 1):
            rr = row + dr * sign
            cc = col + dc * sign

            while (
                0 <= rr < BOARD_SIZE
                and 0 <= cc < BOARD_SIZE
                and board[rr][cc] == player
            ):
                count += 1
                rr += dr * sign
                cc += dc * sign

        if count >= WIN_LENGTH:
            return True

    return False


def legal_actions(board, player, flips_left):
    """Vrátí všechny legální tahy podle pravidel arény."""
    opponent = other(player)
    actions = []

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            if board[row][col] == ".":
                actions.append(("place", row, col))
            elif board[row][col] == opponent and flips_left > 0:
                actions.append(("flip", row, col))

    return actions


def simulate_action(board, player, action):
    """Provede tah na kopii desky a vrátí novou desku."""
    action_type, row, col = action
    result = copy_board(board)

    if action_type == "place":
        if result[row][col] != ".":
            raise ValueError("Pokus o položení na obsazené pole.")
    elif action_type == "flip":
        if result[row][col] != other(player):
            raise ValueError("FLIP lze použít pouze na soupeřův kámen.")
    else:
        raise ValueError(f"Neznámý typ tahu: {action_type}")

    # U FLIPu se soupeřův kámen změní na náš.
    result[row][col] = player
    return result


def winning_action(board, player, flips_left):
    """Najde tah, kterým může hráč okamžitě vyhrát."""
    for action in legal_actions(board, player, flips_left):
        new_board = simulate_action(board, player, action)
        _, row, col = action

        if has_five_through(new_board, player, row, col):
            return action

    return None


def opponent_can_win_next(board, opponent, opponent_flips):
    """
    Zjistí, jestli má soupeř po našem tahu alespoň jeden okamžitý
    vítězný tah. Kontroluje položení kamene i FLIP.
    """
    return winning_action(board, opponent, opponent_flips) is not None


def neural_scores(board, player, my_flips, opponent_flips):
    state = encode_state(board, player, my_flips, opponent_flips)

    x = torch.tensor(
        [state],
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():
        return model(x)[0].detach().cpu().tolist()


def window_score(board, player):
    """
    Jednoduché poziční hodnocení pro případ, kdy je nutné použít FLIP.
    Oceňuje vlastní kameny v možných pětičlenných řadách a penalizuje
    řady, ve kterých už má kameny soupeř.
    """
    opponent = other(player)
    score = 0

    # Váhy pro 1 až 5 vlastních kamenů v čistém okně.
    weights = (0, 1, 8, 60, 500, 100000)

    directions = (
        (1, 0),
        (0, 1),
        (1, 1),
        (1, -1)
    )

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            for dr, dc in directions:
                end_row = row + (WIN_LENGTH - 1) * dr
                end_col = col + (WIN_LENGTH - 1) * dc

                if not (
                    0 <= end_row < BOARD_SIZE
                    and 0 <= end_col < BOARD_SIZE
                ):
                    continue

                cells = [
                    board[row + i * dr][col + i * dc]
                    for i in range(WIN_LENGTH)
                ]

                own_count = cells.count(player)
                enemy_count = cells.count(opponent)

                if enemy_count == 0:
                    score += weights[own_count]

                if own_count == 0:
                    score -= weights[enemy_count] * 1.15

    return score


def choose_best_flip(board, player, flips_left, opponent_flips, actions):
    """Vybere nejlepší bezpečný FLIP podle pozičního hodnocení."""
    best_action = None
    best_score = float("-inf")
    opponent = other(player)

    for action in actions:
        new_board = simulate_action(board, player, action)

        if opponent_can_win_next(new_board, opponent, opponent_flips):
            continue

        score = window_score(new_board, player)

        if score > best_score:
            best_score = score
            best_action = action

    return best_action


def next_move(board, my_color, my_flips, opponent_flips):
    """
    Rozhraní očekávané FLIP arénou:
    vrací tuple ("place"/"flip", row, col).
    """

    if my_color not in ("R", "B"):
        raise ValueError(f"Neznámá barva hráče: {my_color}")

    if len(board) != BOARD_SIZE:
        raise ValueError("Herní deska nemá správnou výšku.")

    opponent = other(my_color)
    actions = legal_actions(board, my_color, my_flips)

    if not actions:
        raise ValueError("Neexistuje žádný legální tah.")

    # 1. Pokud můžeme okamžitě vyhrát položením nebo FLIPem, uděláme to.
    action = winning_action(board, my_color, my_flips)
    if action is not None:
        return action

    # 2. Rozdělíme legální tahy na položení a FLIPy.
    place_actions = [
        action for action in actions if action[0] == "place"
    ]
    flip_actions = [
        action for action in actions if action[0] == "flip"
    ]

    # 3. Zkusíme najít tah, po kterém soupeř nemůže hned vyhrát.
    safe_places = []

    for action in place_actions:
        new_board = simulate_action(board, my_color, action)

        if not opponent_can_win_next(
            new_board, opponent, opponent_flips
        ):
            safe_places.append(action)

    # 4. Pokud existuje bezpečné položení, vybereme z něj nejlepší
    #    podle neuronové sítě.
    if safe_places:
        scores = neural_scores(
            board, my_color, my_flips, opponent_flips
        )

        return max(
            safe_places,
            key=lambda action: scores[action[1] * BOARD_SIZE + action[2]]
        )

    # 5. Pokud bezpečné položení neexistuje, zkusíme odvrátit prohru
    #    pomocí FLIPu (například převrátit jeden ze soupeřových čtyř kamenů).
    best_flip = choose_best_flip(
        board,
        my_color,
        my_flips,
        opponent_flips,
        flip_actions
    )

    if best_flip is not None:
        return best_flip

    # 6. Pokud nelze hrozbu úplně odvrátit, vybereme nejlepší dostupný
    #    tah podle sítě. Tohle je nouzová varianta.
    if place_actions:
        scores = neural_scores(
            board, my_color, my_flips, opponent_flips
        )

        return max(
            place_actions,
            key=lambda action: scores[action[1] * BOARD_SIZE + action[2]]
        )

    # Poslední možnost: FLIP, který nejlépe zlepší naši pozici.
    if flip_actions:
        return max(
            flip_actions,
            key=lambda action: window_score(
                simulate_action(board, my_color, action),
                my_color
            )
        )

    raise ValueError("AI nedokázala najít legální tah.")
