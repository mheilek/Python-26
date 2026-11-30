
import os
import numpy as np
import torch
import torch.nn as nn

NAME = "Flip Neural Network"

BOARD_SIZE = 10
INPUT_SIZE = 102
OUTPUT_SIZE = 100

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "weights.npz"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


class FlipNet(nn.Module):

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


# ==========================================
# NAČTENÍ NPZ MODELU
# ==========================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model nebyl nalezen: {MODEL_PATH}"
    )

model = FlipNet().to(DEVICE)

data = np.load(MODEL_PATH)

# Očekávané názvy polí v NPZ:
# network.0.weight
# network.0.bias
# network.2.weight
# network.2.bias
# network.4.weight
# network.4.bias

state_dict = {}

for key in model.state_dict().keys():

    if key not in data:
        raise ValueError(
            f"V NPZ chybí váha: {key}"
        )

    state_dict[key] = torch.tensor(
        data[key],
        dtype=torch.float32,
        device=DEVICE
    )

model.load_state_dict(state_dict)
model.eval()

data.close()

print(f"AI model načten: {MODEL_PATH}")


# ==========================================
# ENCODING
# ==========================================

def encode_state(board, player, my_flips, opponent_flips):

    opponent = "B" if player == "R" else "R"

    state = []

    for row in board:
        for cell in row:

            if cell == ".":
                state.append(0.0)

            elif cell == player:
                state.append(1.0)

            elif cell == opponent:
                state.append(-1.0)

            else:
                raise ValueError(
                    f"Neznámá hodnota: {cell}"
                )

    state.append(my_flips / 3.0)
    state.append(opponent_flips / 3.0)

    return state


# ==========================================
# VÝBĚR TAHU
# ==========================================

def next_move(board, my_color, my_flips, opponent_flips):

    legal_moves = [
        (r, c)
        for r in range(BOARD_SIZE)
        for c in range(BOARD_SIZE)
        if board[r][c] == "."
    ]

    if not legal_moves:
        raise ValueError(
            "Na desce není žádné volné políčko."
        )

    state = encode_state(
        board,
        my_color,
        my_flips,
        opponent_flips
    )

    x = torch.tensor(
        [state],
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():

        outputs = model(x)[0]

        # Maskování obsazených polí
        outputs = outputs.clone()

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):

                if board[r][c] != ".":
                    outputs[r * BOARD_SIZE + c] = -1e9

        best_index = int(
            torch.argmax(outputs).item()
        )

    row = best_index // BOARD_SIZE
    col = best_index % BOARD_SIZE

    return ("place", row, col)
