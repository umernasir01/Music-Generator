# =============================================================
#  train.py  —  AI Music Generator
#  What this file does:
#    1. Loads the preprocessed data from preprocess.py
#    2. Builds an LSTM neural network
#    3. Trains the model on your note sequences
#    4. Saves the best model to the models/ folder
# =============================================================

import os
import pickle
import numpy as np
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout, Input
from keras.callbacks import ModelCheckpoint, EarlyStopping

# ── Settings ─────────────────────────────────────────────────
SEQUENCE_LEN = 50      # must match what you used in preprocess.py
EPOCHS       = 50      # how many training rounds (more = better music, slower)
BATCH_SIZE   = 64      # how many samples processed at once
MODEL_PATH   = "models/best_model.keras"
# ─────────────────────────────────────────────────────────────


def load_data():
    """Load everything that preprocess.py saved to disk."""

    print("Loading preprocessed data...")

    required = ["X.npy", "y.npy", "n_vocab.pkl"]
    for f in required:
        if not os.path.exists(f):
            print(f"[ERROR] Missing file: {f}")
            print("        Run preprocess.py first!")
            exit()

    X       = np.load("X.npy")
    y       = np.load("y.npy")

    with open("n_vocab.pkl", "rb") as f:
        n_vocab = pickle.load(f)

    print(f"  X shape  : {X.shape}   ← (samples, sequence_length, 1)")
    print(f"  y shape  : {y.shape}   ← (samples, vocabulary_size)")
    print(f"  Vocab size: {n_vocab} unique notes/chords\n")

    return X, y, n_vocab


def build_model(sequence_len, n_vocab):
    """
    Build the LSTM neural network.

    Architecture:
      Input → LSTM → Dropout → LSTM → Dropout → Dense → Softmax output

    LSTM   : learns patterns in sequences of notes
    Dropout: randomly turns off neurons during training to prevent
             the model from just memorising the data (overfitting)
    Dense  : standard fully-connected layer
    Softmax: turns the final numbers into probabilities (one per note)
             the note with the highest probability is predicted as next
    """

    model = Sequential([
        Input(shape=(sequence_len, 1)),

        LSTM(256, return_sequences=True),   # first LSTM — passes output to next LSTM
        Dropout(0.3),                        # drop 30% of neurons randomly

        LSTM(256),                           # second LSTM — summarises the sequence
        Dropout(0.3),

        Dense(128, activation='relu'),       # learn higher-level patterns
        Dense(n_vocab, activation='softmax') # output: probability for each note
    ])

    model.compile(
        loss='categorical_crossentropy',  # standard loss for classification
        optimizer='adam'                  # adaptive learning rate — best default
    )

    return model


def train(model, X, y):
    """
    Train the model and save the best version automatically.

    Callbacks used:
      ModelCheckpoint : saves the model whenever the loss improves
      EarlyStopping   : stops training if loss doesn't improve for
                        10 epochs in a row (saves time)
    """

    os.makedirs("models", exist_ok=True)   # create models/ folder if needed

    callbacks = [
        ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor='loss',
            save_best_only=True,           # only save when loss improves
            verbose=1
        ),
        EarlyStopping(
            monitor='loss',
            patience=10,                   # stop after 10 rounds of no improvement
            verbose=1,
            restore_best_weights=True
        )
    ]

    print(f"Starting training for up to {EPOCHS} epochs...")
    print("(The model saves automatically whenever it improves)\n")

    history = model.fit(
        X, y,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks
    )

    return history


def print_summary(history):
    """Print a short summary of how training went."""

    losses = history.history['loss']
    print("\n" + "=" * 50)
    print("  Training complete!")
    print("=" * 50)
    print(f"  Epochs run      : {len(losses)}")
    print(f"  Starting loss   : {losses[0]:.4f}")
    print(f"  Final loss      : {losses[-1]:.4f}")
    print(f"  Best model saved: {MODEL_PATH}")

    if losses[-1] < 1.0:
        print("\n  Quality hint: Loss is below 1.0 — good results expected!")
    elif losses[-1] < 2.0:
        print("\n  Quality hint: Loss is below 2.0 — decent results, try more epochs.")
    else:
        print("\n  Quality hint: Loss is still high — try running more epochs.")

    print("=" * 50)
    print("\nNext step: run generate.py to create your music!")


# ── Run everything ────────────────────────────────────────────
if __name__ == "__main__":

    print("=" * 50)
    print("  AI Music Generator — Training")
    print("=" * 50 + "\n")

    # Step 1: Load data
    X, y, n_vocab = load_data()

    # Step 2: Build the model
    model = build_model(SEQUENCE_LEN, n_vocab)
    print("Model architecture:")
    model.summary()
    print()

    # Step 3: Train
    history = train(model, X, y)

    # Step 4: Summary
    print_summary(history)