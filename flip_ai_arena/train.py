import os
import glob
import json
import random

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader


# ==========================================
# NASTAVENI
# ==========================================

LOGS_DIR = "logs"
MODEL_PATH = "flip_model.pth"

EPOCHS = 1000
BATCH_SIZE = 64
LEARNING_RATE = 0.001

BOARD_SIZE = 10
INPUT_SIZE = 102
OUTPUT_SIZE = 100

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CANDIDATE_PATH = "flip_model_candidate.pth"

TOURNAMENT_GAMES = 40
REQUIRED_SCORE = 0.60

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ==========================================
# NEURONOVA SIT
# ==========================================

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
    
def model_move(model, board, player):
    opponent = "B" if player == "R" else "R"

    state = []

    for row in board:
        for cell in row:
            if cell == ".":
                state.append(0.0)
            elif cell == player:
                state.append(1.0)
            else:
                state.append(-1.0)

    # Oba modely mají během turnaje všechny FLIPy
    state.extend([1.0, 1.0])

    x = torch.tensor(
        [state],
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():
        outputs = model(x)[0].clone()

        for r in range(10):
            for c in range(10):
                if board[r][c] != ".":
                    outputs[r * 10 + c] = -1e9

        return int(outputs.argmax().item())


def check_winner(board, player):
    directions = [
        (1, 0),
        (0, 1),
        (1, 1),
        (1, -1)
    ]

    for r in range(10):
        for c in range(10):
            if board[r][c] != player:
                continue

            for dr, dc in directions:
                cells = []

                for i in range(5):
                    rr = r + dr * i
                    cc = c + dc * i

                    if not (0 <= rr < 10 and 0 <= cc < 10):
                        break

                    cells.append(board[rr][cc])

                if len(cells) == 5 and all(
                    cell == player for cell in cells
                ):
                    return True

    return False


def play_test_game(old_model, new_model, new_is_red):

    board = [
        ["."] * 10
        for _ in range(10)
    ]

    for move_no in range(100):

        player = "R" if move_no % 2 == 0 else "B"

        if player == "R":
            model = new_model if new_is_red else old_model
        else:
            model = old_model if new_is_red else new_model

        index = model_move(model, board, player)

        r = index // 10
        c = index % 10

        board[r][c] = player

        if check_winner(board, player):
            if (player == "R") == new_is_red:
                return "new"
            return "old"

    return "draw"


def tournament(old_model, new_model):

    results = {
        "new": 0,
        "old": 0,
        "draw": 0
    }

    for game in range(TOURNAMENT_GAMES):

        # Střídání barev nového modelu
        new_is_red = game % 2 == 0

        result = play_test_game(
            old_model,
            new_model,
            new_is_red
        )

        results[result] += 1

        print(
            f"Test {game + 1}/{TOURNAMENT_GAMES}: "
            f"{result} | "
            f"NEW {results['new']} : "
            f"OLD {results['old']} : "
            f"REMÍZY {results['draw']}"
        )

    score = (
        results["new"] + results["draw"] * 0.5
    ) / TOURNAMENT_GAMES

    print("\n========== VÝSLEDEK TURNAJE ==========")
    print("Nový model:", results["new"])
    print("Starý model:", results["old"])
    print("Remízy:", results["draw"])
    print(f"Úspěšnost nového modelu: {score * 100:.1f}%")

    return score



# ==========================================
# PREVOD HERNÍ DESKY
# ==========================================

def encode_board(board, player):

    result = []

    for row in board:

        if len(row) != BOARD_SIZE:
            raise ValueError("Spatna sirka herni desky")

        for cell in row:

            if cell == ".":
                result.append(0)

            elif cell == player:
                result.append(1)

            elif cell in ("R", "B"):
                result.append(-1)

            else:
                raise ValueError(
                    f"Neznama hodnota pole: {cell}"
                )

    return result


# ==========================================
# NACITANI JSONL LOGU
# ==========================================


def load_games():

    games = {}

    files = []

    # Hledani vsech logu vcetne podslozek
    for root, dirs, filenames in os.walk(LOGS_DIR):

        for filename in filenames:

            if filename.lower().endswith(
                (".jsonl", ".json", ".log", ".txt")
            ):
                files.append(
                    os.path.join(root, filename)
                )

    print(f"Nalezeno souboru: {len(files)}")
    print("Soubory:", files)

    if not files:
        print("Nenasel jsem zadne logy!")
        print("Hledam v:", os.path.abspath(LOGS_DIR))
        return games

    total_moves = 0
    human_moves = 0

    for file in files:

        print(f"\nNacitam: {file}")

        with open(
            file,
            "r",
            encoding="utf-8-sig"
        ) as f:

            for line_number, line in enumerate(f, 1):

                if not line.strip():
                    continue

                try:
                    record = json.loads(line)

                except json.JSONDecodeError as e:

                    print(
                        f"Chyba JSON na radku {line_number}: {e}"
                    )
                    continue

                if not isinstance(record, dict):
                    continue

                game_id = record.get("game_id")

                if game_id is None:
                    continue

                # Unikatni identifikace partie i pri vice souborech
                game_key = (file, game_id)

                game = games.setdefault(
                    game_key,
                    {
                        "max_flips": 3,
                        "samples": []
                    }
                )

                if record.get("type") == "game_start":

                    game["max_flips"] = record.get(
                        "max_flips", 3
                    )

                    continue

                if record.get("type") != "move":
                    continue

                total_moves += 1

                # Pouze tahy cloveka
                if record.get("controller") != "human":
                    continue

                if record.get("action") != "place":
                    continue

                if record.get("illegal", False):
                    continue

                player = record.get("player")

                if player not in ("R", "B"):
                    continue

                try:

                    board = record["board_before"]

                    if len(board) != 10:
                        continue

                    # Prevod desky z pohledu hrace
                    state_board = []

                    for row in board:

                        if len(row) != 10:
                            raise ValueError("Spatny rozmer desky")

                        for cell in row:

                            if cell == ".":
                                state_board.append(0)

                            elif cell == player:
                                state_board.append(1)

                            elif cell in ("R", "B"):
                                state_board.append(-1)

                            else:
                                raise ValueError(
                                    f"Neznama bunka: {cell}"
                                )

                    row = int(record["row"])
                    col = int(record["col"])

                    if not (0 <= row < 10 and 0 <= col < 10):
                        continue

                    target = row * 10 + col

                    # Cilove pole musi byt prazdne
                    if state_board[target] != 0:
                        continue

                    flips = record.get(
                        "flips_before", {}
                    )

                    opponent = "B" if player == "R" else "R"

                    max_flips = max(game["max_flips"], 1)

                    own_flips = (
                        flips.get(player, 0) / max_flips
                    )

                    enemy_flips = (
                        flips.get(opponent, 0) / max_flips
                    )

                    state = state_board + [
                        own_flips,
                        enemy_flips
                    ]

                    game["samples"].append(
                        (state, target)
                    )

                    human_moves += 1

                except (KeyError, ValueError, TypeError) as e:

                    print(
                        f"Preskakuji radek {line_number}: {e}"
                    )

    print("\n========== NACITANI DOKONCENO ==========")
    print(f"Vsech tahů: {total_moves}")
    print(f"Tahu cloveka: {human_moves}")
    print(f"Nalezenych partii: {len(games)}")

    return games


# ==========================================
# ROZDELENI PODLE CELÝCH PARTII
# ==========================================

def split_games(games):

    game_ids = [
        game_id
        for game_id, game in games.items()
        if game["samples"]
    ]

    random.shuffle(game_ids)

    n = len(game_ids)

    if n < 2:
        return game_ids, [], []

    if n == 2:
        return game_ids[:1], game_ids[1:], []

    if n == 3:
        return game_ids[:1], game_ids[1:2], game_ids[2:]

    train_count = int(n * 0.8)
    val_count = max(1, int(n * 0.1))

    return (
        game_ids[:train_count],
        game_ids[train_count:train_count + val_count],
        game_ids[train_count + val_count:]
    )


# ==========================================
# VYHODNOCENI
# ==========================================

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for states, targets in loader:

            states = states.to(DEVICE)
            targets = targets.to(DEVICE)

            outputs = model(states)

            # Obsazena pole nemohou byt cilovym tahem
            outputs = outputs.masked_fill(
                states[:, :100] != 0,
                -1e9
            )

            loss = criterion(outputs, targets)

            total_loss += loss.item() * len(targets)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == targets
            ).sum().item()

            total += len(targets)

    if total == 0:
        return 0, 0

    return total_loss / total, correct / total * 100


# ==========================================
# TRENOVANI
# ==========================================
def collect_samples(games, game_ids):

    samples = []

    for game_id in game_ids:
        samples.extend(
            games[game_id]["samples"]
        )

    return samples

def train():

    games = load_games()

    train_ids, val_ids, test_ids = split_games(
        games
    )

    train_samples = collect_samples(
        games, train_ids
    )

    val_samples = collect_samples(
        games, val_ids
    )

    test_samples = collect_samples(
        games, test_ids
    )

    print("\n========== DATA ==========")

    print(f"Partii celkem: {len(games)}")
    print(f"Trenovaci tahy: {len(train_samples)}")
    print(f"Validacni tahy: {len(val_samples)}")
    print(f"Testovaci tahy: {len(test_samples)}")

    if len(train_samples) == 0:
        print("Nemam zadna trenovaci data!")
        return

    def make_loader(samples, shuffle):

        X = np.array(
            [s[0] for s in samples],
            dtype=np.float32
        )

        Y = np.array(
            [s[1] for s in samples],
            dtype=np.int64
        )

        dataset = TensorDataset(
            torch.tensor(X),
            torch.tensor(Y)
        )

        return DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=shuffle
        )

    train_loader = make_loader(
        train_samples, True
    )

    val_loader = make_loader(
        val_samples, False
    ) if val_samples else None

    test_loader = make_loader(
        test_samples, False
    ) if test_samples else None

    old_model = None

    if os.path.exists(MODEL_PATH):

        print("\nNačítám současného šampiona...")

        old_model = FlipNet().to(DEVICE)

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        old_model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        old_model.eval()

        model = FlipNet().to(DEVICE)

        model.load_state_dict(
            old_model.state_dict()
        )

        print("Nový kandidát vychází ze starého modelu.")

    else:

        print("První trénování – zatím není žádný šampion.")

        model = FlipNet().to(DEVICE)

    if os.path.exists(MODEL_PATH):
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
    )

        model.load_state_dict(checkpoint["model_state_dict"])

        print("Načten předchozí model – pokračuji v učení.")
    else:
            print("Vytvářím nový model.")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.CrossEntropyLoss()

    best_loss = float("inf")

    print("\n========== TRENOVANI ==========")
    print(f"Zařízení: {DEVICE}")

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0

        for states, targets in train_loader:

            states = states.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(states)

            # Maskovani obsazenych poli
            outputs = outputs.masked_fill(
                states[:, :100] != 0,
                -1e9
            )

            loss = criterion(outputs, targets)

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * len(targets)

        train_loss = (
            total_loss / len(train_samples)
        )

        if val_loader is not None:

            val_loss, val_accuracy = evaluate(
                model,
                val_loader,
                criterion
            )

            score = val_loss

            print(
                f"Epoch {epoch+1:02d}/{EPOCHS} | "
                f"Train loss: {train_loss:.4f} | "
                f"Val loss: {val_loss:.4f} | "
                f"Val accuracy: {val_accuracy:.2f}%"
            )

        else:

            score = train_loss

            print(
                f"Epoch {epoch+1:02d}/{EPOCHS} | "
                f"Train loss: {train_loss:.4f}"
            )

        print("\n========== KANDIDÁT DOKONČEN ==========")

    candidate_checkpoint = {
        "model_state_dict": model.state_dict(),
        "input_size": INPUT_SIZE,
        "board_size": BOARD_SIZE,
        "max_flips": 3
    }

    if old_model is None:

        # První model automaticky získává pozici šampiona
        torch.save(candidate_checkpoint, MODEL_PATH)

        print("První šampion uložen:", MODEL_PATH)

    else:

        torch.save(
            candidate_checkpoint,
            CANDIDATE_PATH
        )

        print("\nSpouštím turnaj OLD vs NEW...")

        model.eval()

        score = tournament(
            old_model,
            model
        )

        if score >= REQUIRED_SCORE:

            os.replace(
                CANDIDATE_PATH,
                MODEL_PATH
            )

            print("\n🏆 NOVÝ MODEL VYHRÁL!")
            print("Nový model se stal šampionem.")

        else:

            os.remove(CANDIDATE_PATH)

            print("\nSTARÝ MODEL OBRÁNIL POZICI.")
            print("Původní flip_model.pth zůstává zachován.")

    print("\nAktuální šampion:", MODEL_PATH)

    print("Model aktualizován a uložen:", MODEL_PATH)

    # Test az po dokonceni trenovani
    if test_loader is not None:

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        test_loss, test_accuracy = evaluate(
            model,
            test_loader,
            criterion
        )

        print(f"Test loss: {test_loss:.4f}")
        print(f"Test accuracy: {test_accuracy:.2f}%")


if __name__ == "__main__":
    train()