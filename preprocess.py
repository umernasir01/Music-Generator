# =============================================================
#  preprocess.py  —  AI Music Generator
#  What this file does:
#    1. Reads every .mid file in the dataset/ folder
#    2. Pulls out all the notes and chords
#    3. Converts them to numbers the AI can understand
#    4. Builds input/output sequence pairs for training
#    5. Saves everything to disk so train.py can use it
# =============================================================

import glob
import pickle
import numpy as np
from music21 import converter, note, chord

# ── Settings ─────────────────────────────────────────────────
DATASET_PATH  = "dataset/*.mid"   # where your MIDI files live
SEQUENCE_LEN  = 50                # how many notes the AI looks at
                                  # at once to predict the next one
# ─────────────────────────────────────────────────────────────


def extract_notes(dataset_path):
    """
    Open every MIDI file and pull out all notes/chords as strings.

    A single note  → stored as its pitch name, e.g. "C4"
    A chord        → stored as dot-separated numbers, e.g. "0.4.7"
    """
    all_notes = []

    midi_files = glob.glob(dataset_path)

    if not midi_files:
        print(f"[ERROR] No MIDI files found at: {dataset_path}")
        print("        Make sure your .mid files are inside the dataset/ folder.")
        return all_notes

    print(f"Found {len(midi_files)} MIDI file(s). Starting extraction...\n")

    for i, file in enumerate(midi_files):
        print(f"  [{i+1}/{len(midi_files)}] Processing: {file}")

        try:
            midi = converter.parse(file)

            # Collect notes from every part/track in the file
            notes_before = len(all_notes)

            for part in midi.recurse().parts:
                for element in part.recurse():
                    if isinstance(element, note.Note):
                        all_notes.append(str(element.pitch))
                    elif isinstance(element, chord.Chord):
                        all_notes.append(
                            '.'.join(str(n) for n in element.normalOrder)
                        )

            # Fallback: if no parts found, grab everything flat
            if len(all_notes) == notes_before:
                for element in midi.flat.notes:
                    if isinstance(element, note.Note):
                        all_notes.append(str(element.pitch))
                    elif isinstance(element, chord.Chord):
                        all_notes.append(
                            '.'.join(str(n) for n in element.normalOrder)
                        )

            extracted = len(all_notes) - notes_before
            print(f"     → {extracted} notes extracted")

        except Exception as e:
            print(f"  [WARNING] Could not process {file}: {e}")
            continue

    return all_notes


def build_sequences(all_notes, sequence_len):
    """
    Slide a window of `sequence_len` notes across the full note list.
    Each window becomes one training example:
        input  → 50 notes
        output → the note that comes right after

    Also builds a vocabulary: maps every unique note to an integer.
    """

    # Vocabulary: every unique note gets a number
    pitches     = sorted(set(all_notes))
    note_to_int = {note: num for num, note in enumerate(pitches)}
    int_to_note = {num: note for note, num in note_to_int.items()}
    n_vocab     = len(pitches)

    print(f"\nVocabulary size: {n_vocab} unique notes/chords")

    # Build the input/output pairs
    inputs  = []
    outputs = []

    for i in range(len(all_notes) - sequence_len):
        seq_in  = all_notes[i : i + sequence_len]       # 50 notes
        seq_out = all_notes[i + sequence_len]            # the next note

        inputs.append([note_to_int[n] for n in seq_in])
        outputs.append(note_to_int[seq_out])

    n_samples = len(inputs)
    print(f"Training sequences created: {n_samples}")

    # Reshape inputs for LSTM:  (samples, time_steps, features)
    # Normalise to 0–1 by dividing by vocabulary size
    X = np.reshape(inputs, (n_samples, sequence_len, 1))
    X = X / float(n_vocab)

    # One-hot encode the output (each note becomes a vector of 0s with one 1)
    y = np.zeros((n_samples, n_vocab))
    for i, output_index in enumerate(outputs):
        y[i][output_index] = 1.0

    return X, y, n_vocab, note_to_int, int_to_note, inputs


def save_data(X, y, n_vocab, note_to_int, int_to_note, inputs, all_notes):
    """Save everything train.py and generate.py will need."""

    np.save("X.npy",     X)
    np.save("y.npy",     y)

    with open("notes.pkl",       "wb") as f: pickle.dump(all_notes,   f)
    with open("note_to_int.pkl", "wb") as f: pickle.dump(note_to_int, f)
    with open("int_to_note.pkl", "wb") as f: pickle.dump(int_to_note, f)
    with open("inputs.pkl",      "wb") as f: pickle.dump(inputs,      f)
    with open("n_vocab.pkl",     "wb") as f: pickle.dump(n_vocab,     f)

    print("\nSaved files:")
    print("  X.npy          ← model inputs")
    print("  y.npy          ← model outputs")
    print("  notes.pkl      ← raw note list")
    print("  note_to_int.pkl")
    print("  int_to_note.pkl")
    print("  inputs.pkl")
    print("  n_vocab.pkl")


# ── Run everything ────────────────────────────────────────────
if __name__ == "__main__":

    print("=" * 50)
    print("  AI Music Generator — Preprocessing")
    print("=" * 50 + "\n")

    # Step 1: Extract notes from all MIDI files
    all_notes = extract_notes(DATASET_PATH)

    if len(all_notes) == 0:
        print("\n[STOPPED] No notes were extracted. Check your dataset/ folder.")
        exit()

    print(f"\nTotal notes extracted: {len(all_notes)}")
    print(f"First 10 notes: {all_notes[:10]}")

    # Step 2: Build training sequences
    X, y, n_vocab, note_to_int, int_to_note, inputs = build_sequences(
        all_notes, SEQUENCE_LEN
    )

    print(f"\nX shape: {X.shape}   ← (samples, sequence_length, 1)")
    print(f"y shape: {y.shape}   ← (samples, vocabulary_size)")

    # Step 3: Save to disk
    save_data(X, y, n_vocab, note_to_int, int_to_note, inputs, all_notes)

    print("\n[DONE] Preprocessing complete! You can now run train.py")
    print("=" * 50)