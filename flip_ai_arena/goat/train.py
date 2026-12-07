
import os
import random
import copy
import time

import torch
import torch.nn as nn
import torch.optim as optim

import bot


# ==================================================
# SETTINGS
# ==================================================

GAMES = 30
GENERATIONS = 10

EPOCHS = 5
BATCH_SIZE = 128

LEARNING_RATE = 0.0005

MAX_GAME_MOVES = 100

EXPLORATION = 0.10

MODEL_FILE = "model_goat.pth"
BACKUP_FILE = "model_goat_backup.pth"

DATA_DIR = "training_data"

DEVICE = torch.device("cpu")

os.makedirs(DATA_DIR, exist_ok=True)

random.seed(42)
torch.manual_seed(42)


# ==================================================
# BOARD
# ==================================================

def create_board():
    return [
        ["."] * 10
        for _ in range(10)
    ]


def switch_turn(color):
    return "B" if color == "R" else "R"


def create_game():
    return {
        "board": create_board(),
        "flips": {
            "R": 3,
            "B": 3
        },
        "turn": "R"
    }


# ==================================================
# DATASET
# ==================================================

class GameDataset(torch.utils.data.Dataset):

    def __init__(self, states, targets):
        self.states = torch.tensor(
            states,
            dtype=torch.float32
        )

        self.targets = torch.tensor(
            targets,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.states)

    def __getitem__(self, index):
        return (
            self.states[index],
            self.targets[index]
        )


# ==================================================
# RANDOM OPPONENT
# ==================================================

def random_opponent_move(board, color, flips):
    legal = bot.get_legal_moves(
        board,
        color,
        flips
    )

    if not legal:
        return None

    # Always take an immediate win.
    for move in legal:
        test = bot.simulate_move(
            board,
            move,
            color
        )

        if test is not None and bot.has_five(test, color):
            return move

    # Sometimes choose a strategically useful move.
    if random.random() < 0.5:

        scored = []

        for move in legal:
            test = bot.simulate_move(
                board,
                move,
                color
            )

            if test is None:
                continue

            score = bot.evaluate_board(
                test,
                color
            )

            scored.append((score, move))

        if scored:
            scored.sort(
                key=lambda x: x[0],
                reverse=True
            )

            return random.choice(
                scored[:min(5, len(scored))]
            )[1]

    return random.choice(legal)


# ==================================================
# GAME SIMULATION
# ==================================================

def play_game(model, game_number):

    game = create_game()

    board = game["board"]
    flips = game["flips"]

    states = []
    targets = []

    turn = "R"

    winner = None
    consecutive_passes = 0

    # Randomly decide which player uses the trained AI.
    ai_color = random.choice(["R", "B"])

    bot.MODEL = model
    model.eval()

    for move_number in range(MAX_GAME_MOVES):

        opponent = switch_turn(turn)

        legal = bot.get_legal_moves(
            board,
            turn,
            flips[turn]
        )

        if not legal:

            consecutive_passes += 1

            if consecutive_passes >= 2:
                break

            turn = opponent
            continue

        consecutive_passes = 0

        if turn == ai_color:

            # Current AI move.
            move = bot.next_move(
                board,
                turn,
                flips[turn],
                flips[opponent]
            )

            if move is None:
                break

            # Save the original state and recommended action.
            state = bot.encode_board(
                board,
                turn,
                flips[turn],
                flips[opponent]
            )

            states.append(state.tolist())

            targets.append(
                move[1] * 10 + move[2]
            )

            # Exploration.
            # Occasionally try another legal move.
            if random.random() < EXPLORATION:
                move = random.choice(legal)

        else:

            # Opponent move.
            move = random_opponent_move(
                board,
                turn,
                flips[turn]
            )

            if move is None:
                break

        new_board = bot.simulate_move(
            board,
            move,
            turn
        )

        if new_board is None:
            break

        board = new_board

        if move[0] == "flip":
            flips[turn] -= 1

        if bot.has_five(board, turn):
            winner = turn
            break

        turn = opponent

    if winner is None:
        if bot.has_five(board, "R"):
            winner = "R"
        elif bot.has_five(board, "B"):
            winner = "B"

    return states, targets, winner, ai_color


# ==================================================
# GENERATE TRAINING DATA
# ==================================================

def generate_data(model, games):

    all_states = []
    all_targets = []

    wins = {
        "AI": 0,
        "OPPONENT": 0,
        "DRAW": 0
    }

    start_time = time.time()

    print("\nGenerating games...", flush=True)

    for game_number in range(games):

        print(
            f"\nGame {game_number + 1}/{games}",
            flush=True
        )

        states, targets, winner, ai_color = play_game(
            model,
            game_number
        )

        all_states.extend(states)
        all_targets.extend(targets)

        if winner is None:
            wins["DRAW"] += 1

        elif winner == ai_color:
            wins["AI"] += 1

        else:
            wins["OPPONENT"] += 1

        print(
            f"Winner: {winner} | "
            f"AI: {wins['AI']} | "
            f"Opponent: {wins['OPPONENT']} | "
            f"Draws: {wins['DRAW']} | "
            f"Positions: {len(all_states)}",
            flush=True
        )

    elapsed = time.time() - start_time

    print("\nData generation finished.", flush=True)

    print(
        f"Time: {elapsed:.1f} seconds",
        flush=True
    )

    print(
        f"Collected positions: {len(all_states)}",
        flush=True
    )

    return all_states, all_targets, wins


# ==================================================
# TRAINING
# ==================================================

def train_model(model, states, targets):

    if len(states) < 10:
        print("Not enough training data!")
        return float("inf")

    dataset = GameDataset(
        states,
        targets
    )

    validation_size = max(
        1,
        int(len(dataset) * 0.15)
    )

    training_size = len(dataset) - validation_size

    train_set, validation_set = torch.utils.data.random_split(
        dataset,
        [training_size, validation_size]
    )

    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_loader = torch.utils.data.DataLoader(
        validation_set,
        batch_size=BATCH_SIZE
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    criterion = nn.CrossEntropyLoss()

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    best_loss = float("inf")

    best_weights = copy.deepcopy(
        model.state_dict()
    )

    for epoch in range(EPOCHS):

        model.train()

        train_loss = 0.0

        for x, y in train_loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()

            output = model(x)

            loss = criterion(output, y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            train_loss += loss.item()

        train_loss /= max(
            1,
            len(train_loader)
        )

        model.eval()

        validation_loss = 0.0

        correct = 0
        total = 0

        with torch.no_grad():

            for x, y in validation_loader:

                x = x.to(DEVICE)
                y = y.to(DEVICE)

                output = model(x)

                loss = criterion(output, y)

                validation_loss += loss.item()

                predictions = output.argmax(dim=1)

                correct += (
                    predictions == y
                ).sum().item()

                total += y.size(0)

        validation_loss /= max(
            1,
            len(validation_loader)
        )

        accuracy = correct / max(1, total)

        scheduler.step(validation_loss)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Validation loss: {validation_loss:.4f} | "
            f"Accuracy: {accuracy * 100:.2f}%",
            flush=True
        )

        if validation_loss < best_loss:

            best_loss = validation_loss

            best_weights = copy.deepcopy(
                model.state_dict()
            )

    model.load_state_dict(best_weights)

    model.eval()

    return best_loss


# ==================================================
# MODEL LOADING
# ==================================================

def load_training_model():

    model = bot.FlipNet().to(DEVICE)

    if not os.path.exists(MODEL_FILE):

        print(
            "No existing model. Creating new model.",
            flush=True
        )

        return model

    print(
        "Loading existing model...",
        flush=True
    )

    try:

        state = torch.load(
            MODEL_FILE,
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(state)

        print(
            "Existing model loaded successfully.",
            flush=True
        )

        return model

    except (RuntimeError, ValueError, KeyError) as error:

        print(
            "Model architecture mismatch!",
            flush=True
        )

        print(error, flush=True)

        print(
            "Creating a fresh model.",
            flush=True
        )

        return bot.FlipNet().to(DEVICE)


# ==================================================
# SAVE MODEL AND DATA
# ==================================================

def save_model(model, filename=MODEL_FILE):

    torch.save(
        model.state_dict(),
        filename
    )

    print(
        f"Saved model: {filename}",
        flush=True
    )


def save_training_data(
    generation,
    states,
    targets,
    wins
):

    filename = os.path.join(
        DATA_DIR,
        f"generation_{generation}_{time.time_ns()}.pt"
    )

    torch.save(
        {
            "states": states,
            "targets": targets,
            "wins": wins
        },
        filename
    )

    print(
        f"Saved dataset: {filename}",
        flush=True
    )
    

def load_all_training_data():

    all_states = []
    all_targets = []

    files = sorted(
        [
            os.path.join(DATA_DIR, filename)
            for filename in os.listdir(DATA_DIR)
            if filename.startswith("generation_")
            and filename.endswith(".pt")
        ]
    )

    print("\nLoading historical training data...", flush=True)

    for filename in files:

        try:
            data = torch.load(
                filename,
                map_location="cpu",
                weights_only=True
            )

            states = data.get("states", [])
            targets = data.get("targets", [])

            # Support tensors as well as Python lists.
            if isinstance(states, torch.Tensor):
                states = states.tolist()

            if isinstance(targets, torch.Tensor):
                targets = targets.tolist()

            if len(states) != len(targets):
                print(
                    f"Skipping corrupted dataset: {filename}",
                    flush=True
                )
                continue

            all_states.extend(states)
            all_targets.extend(targets)

            print(
                f"Loaded {len(states)} positions from "
                f"{os.path.basename(filename)}",
                flush=True
            )

        except Exception as error:

            print(
                f"Could not load {filename}: {error}",
                flush=True
            )

    print(
        f"\nTotal historical positions: {len(all_states)}",
        flush=True
    )

    return all_states, all_targets



# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 55)
    print("              GOAT AI TRAINING")
    print("=" * 55)

    model = load_training_model()

    best_model_loss = float("inf")

    for generation in range(1, GENERATIONS + 1):

        print("\n" + "=" * 55)
        print(f"GENERATION {generation}/{GENERATIONS}")
        print("=" * 55)

        states, targets, wins = generate_data(
            model,
            GAMES
        )

        if len(states) < 10:

            print(
                "Not enough data. Skipping generation.",
                flush=True
            )

            continue

        
# Save newly generated experience.
        save_training_data(
            generation,
            states,
            targets,
            wins
        )

        # Load ALL previous generations, including the new one.
        old_states, old_targets = load_all_training_data()

        # Combine historical and new experience.
        training_states = old_states
        training_targets = old_targets

        print("\nTraining dataset summary:", flush=True)

        print(
            f"New positions: {len(states)}",
            flush=True
        )

        print(
            f"Historical + new positions: {len(training_states)}",
            flush=True
        )

        print("\nStarting neural network training...", flush=True)

        old_weights = copy.deepcopy(
            model.state_dict()
        )

        loss = train_model(
            model,
            training_states,
            training_targets
        )

        
        print(
            f"\nGeneration {generation} validation loss: "
            f"{loss:.5f}",
            flush=True
        )

        if loss < best_model_loss:

            best_model_loss = loss

            save_model(model)

            print(
                "New best validation loss!",
                flush=True
            )

        else:

            print(
                "Validation loss did not improve.",
                flush=True
            )

            # Keep current in-memory training model,
            # but retain the best model file.
            # Restore the previous model only if training failed.
            if not torch.isfinite(torch.tensor(loss)):
                model.load_state_dict(old_weights)

        bot.MODEL = model
        model.eval()

    print("\n" + "=" * 55)
    print("              TRAINING COMPLETE")
    print("=" * 55)

    print(
        f"Best validation loss: {best_model_loss:.5f}",
        flush=True
    )


if __name__ == "__main__":
    main()
 