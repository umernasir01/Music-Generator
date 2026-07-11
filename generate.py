# =============================================================
#  generate.py  —  AI Music Generator (with Mood System)
#  What this file does:
#    1. Asks the user to pick a mood
#    2. Loads the trained model from models/
#    3. Applies mood settings (tempo, note duration, octave shift)
#    4. Generates a unique melody per mood
#    5. Saves to generated/happy_1.mid, sad_1.mid, etc.
# =============================================================

import os
import pickle
import random
import numpy as np
from keras.models import load_model
from music21 import instrument, note, chord, stream, tempo
import subprocess
import tkinter as tk
from tkinter import ttk, messagebox

# ── Fixed Settings ────────────────────────────────────────────
MODEL_PATH   = "models/best_model.keras"
SEQUENCE_LEN = 50      # must match preprocess.py
NOTES_TO_GEN = 200     # number of notes to generate
HOW_MANY     = 1       # how many songs per run (change to 3 for batch)
# ─────────────────────────────────────────────────────────────

# ── Mood Profiles ─────────────────────────────────────────────
# Each mood changes 4 things:
#   temperature  → how random/creative the note choices are
#   note_duration→ how long each note is held (in quarter lengths)
#   bpm          → beats per minute (speed of the music)
#   octave_shift → shift all notes up or down by N octaves
#   description  → shown to the user

MOOD_PROFILES = {
    "happy": {
        "temperature"  : 0.8,    # confident, less random
        "note_duration": 0.4,    # short, bouncy notes
        "bpm"          : 140,    # fast and upbeat
        "octave_shift" : 1,      # higher pitch = brighter sound
        "description"  : "Bright, fast, and uplifting 🌟"
    },
    "sad": {
        "temperature"  : 1.1,    # slightly more wandering
        "note_duration": 1.2,    # long, slow notes
        "bpm"          : 60,     # slow and heavy
        "octave_shift" : -1,     # lower pitch = darker sound
        "description"  : "Slow, deep, and melancholic 🌧️"
    },
    "calm": {
        "temperature"  : 0.9,
        "note_duration": 0.8,    # medium length, flowing
        "bpm"          : 80,     # relaxed pace
        "octave_shift" : 0,      # neutral pitch range
        "description"  : "Gentle, peaceful, and relaxing 🌿"
    },
    "angry": {
        "temperature"  : 1.4,    # very random and chaotic
        "note_duration": 0.2,    # very short, sharp notes
        "bpm"          : 180,    # very fast and aggressive
        "octave_shift" : 0,
        "description"  : "Fast, sharp, and intense ⚡"
    },
    "romantic": {
        "temperature"  : 0.85,
        "note_duration": 1.0,    # warm, held notes
        "bpm"          : 72,     # slow waltz-like pace
        "octave_shift" : 0,
        "description"  : "Warm, flowing, and tender 🌹"
    },
    "mysterious": {
        "temperature"  : 1.3,    # unpredictable note choices
        "note_duration": 0.9,
        "bpm"          : 70,     # slow and suspenseful
        "octave_shift" : -1,     # darker register
        "description"  : "Dark, suspenseful, and unpredictable 🌙"
    },
}
# ─────────────────────────────────────────────────────────────


def ask_mood():
    """Show the user the available moods and return their choice."""

    print("\nAvailable moods:")
    print("─" * 40)
    for name, profile in MOOD_PROFILES.items():
        print(f"  {name:<12} → {profile['description']}")
    print("─" * 40)

    while True:
        choice = input("\nEnter a mood: ").strip().lower()
        if choice in MOOD_PROFILES:
            return choice
        else:
            valid = ', '.join(MOOD_PROFILES.keys())
            print(f"  [!] '{choice}' is not recognised. Choose from: {valid}")


def load_data():
    """Load the vocabulary and training sequences saved by preprocess.py."""

    print("\nLoading data...")
    required = ["n_vocab.pkl", "int_to_note.pkl", "inputs.pkl"]
    for f in required:
        if not os.path.exists(f):
            print(f"[ERROR] Missing file: {f}")
            print("        Run preprocess.py first!")
            exit()

    with open("n_vocab.pkl",     "rb") as f: n_vocab     = pickle.load(f)
    with open("int_to_note.pkl", "rb") as f: int_to_note = pickle.load(f)
    with open("inputs.pkl",      "rb") as f: inputs      = pickle.load(f)

    print(f"  Vocabulary size : {n_vocab}")
    print(f"  Seed sequences  : {len(inputs)}")
    return n_vocab, int_to_note, inputs


def load_trained_model(model_path):
    """Load the LSTM model that train.py saved."""

    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found at: {model_path}")
        print("        Run train.py first!")
        exit()

    print(f"  Loading model: {model_path}")
    model = load_model(model_path)
    print("  Model loaded!\n")
    return model


def sample_with_temperature(predictions, temperature):
    """
    Pick the next note using temperature sampling.
    Low  temp → safer, predictable choices (happy, calm)
    High temp → bolder, surprising choices (angry, mysterious)
    """
    predictions = np.array(predictions).astype('float64')
    predictions = np.log(predictions + 1e-8) / temperature
    predictions = np.exp(predictions)
    predictions = predictions / predictions.sum()
    return np.random.choice(len(predictions), p=predictions)


def generate_notes(model, inputs, int_to_note, n_vocab, temperature):
    """Generate a sequence of notes using the trained model."""

    start   = random.randint(0, len(inputs) - 1)
    pattern = list(inputs[start])
    generated = []

    print(f"  Generating {NOTES_TO_GEN} notes...")

    for i in range(NOTES_TO_GEN):
        x          = np.reshape(pattern, (1, SEQUENCE_LEN, 1)) / float(n_vocab)
        prediction = model.predict(x, verbose=0)[0]
        index      = sample_with_temperature(prediction, temperature)

        generated.append(int_to_note[index])
        pattern = pattern[1:] + [index]

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{NOTES_TO_GEN} notes done...")

    return generated


def notes_to_midi(generated_notes, output_path, mood_profile):
    """
    Convert generated notes to a MIDI file, applying mood settings:
      - note_duration : controls how long each note is held
      - octave_shift  : shifts all notes up/down for brightness/darkness
      - bpm           : sets the playback speed via a tempo marking
    """

    output_notes  = []
    offset        = 0
    note_duration = mood_profile["note_duration"]
    octave_shift  = mood_profile["octave_shift"]
    bpm           = mood_profile["bpm"]

    for pattern in generated_notes:

        if '.' in pattern:
            # Chord
            note_numbers = pattern.split('.')
            chord_notes  = []
            for num in note_numbers:
                n              = note.Note(int(num))
                n.storedInstrument = instrument.Piano()
                # Apply octave shift
                if n.octave is not None:
                    n.octave = max(1, min(8, n.octave + octave_shift))
                chord_notes.append(n)
            new_chord             = chord.Chord(chord_notes)
            new_chord.offset      = offset
            new_chord.duration.quarterLength = note_duration
            output_notes.append(new_chord)

        else:
            # Single note
            try:
                if pattern.isdigit():
                    new_note = note.Note(int(pattern))
                else:
                    new_note = note.Note(pattern)

                # Apply octave shift
                if new_note.octave is not None:
                    new_note.octave = max(1, min(8, new_note.octave + octave_shift))
                new_note.offset = offset
                new_note.duration.quarterLength  = note_duration
                new_note.storedInstrument        = instrument.Piano()
                output_notes.append(new_note)

            except Exception as e:
                print(f"  [WARNING] Skipping note '{pattern}': {e}")
                continue

        offset += note_duration   # space notes based on duration

    # Add a tempo marking at the very beginning
    midi_stream = stream.Stream()
    midi_stream.append(tempo.MetronomeMark(number=bpm))
    for n in output_notes:
        midi_stream.append(n)

    os.makedirs("generated", exist_ok=True)
    midi_stream.write('midi', fp=output_path)
    print(f"  Saved → {output_path}")


def get_output_path(mood):
    """Auto-number files so we never overwrite old songs e.g. happy_3.mid"""
    existing = [
        f for f in os.listdir("generated")
        if f.startswith(mood + "_") and f.endswith(".mid")
    ]
    return f"generated/{mood}_{len(existing) + 1}.mid"


# GUI
import tkinter as tk
from tkinter import ttk, messagebox
import threading

# Mood display names
MOOD_DISPLAY = {
    "happy": "🌞 Happy",
    "sad": "🌧 Sad",
    "calm": "🌿 Calm",
    "angry": "⚡ Angry",
    "romantic": "🌹 Romantic",
    "mysterious": "🌙 Mysterious"
}

def refresh_song_list():
    song_list.delete(0, tk.END)

    os.makedirs("generated", exist_ok=True)

    songs = sorted(
        [f for f in os.listdir("generated") if f.endswith(".mid")],
        reverse=True
    )

    for song in songs:
        song_list.insert(tk.END, song)


def play_selected_song():
    selection = song_list.curselection()

    if not selection:
        messagebox.showwarning(
            "No Selection",
            "Please select a song."
        )
        return

    filename = song_list.get(selection[0])

    full_path = os.path.abspath(
        os.path.join("generated", filename)
    )


    try:
        os.startfile(full_path)

    except Exception as e:
        messagebox.showerror(
            "Playback Error",
            str(e)
        )

def generate_music():
    try:
        mood_key = mood_map[mood_var.get()]
        profile = MOOD_PROFILES[mood_key]

        status_var.set("Loading data...")
        progress.start(10)

        n_vocab, int_to_note, inputs = load_data()

        status_var.set("Loading AI model...")
        model = load_trained_model(MODEL_PATH)

        status_var.set("Generating melody...")
        generated_notes = generate_notes(
            model,
            inputs,
            int_to_note,
            n_vocab,
            profile["temperature"]
        )

        status_var.set("Creating MIDI file...")

        output_path = get_output_path(mood_key)

        notes_to_midi(
            generated_notes,
            output_path,
            profile
        )

        refresh_song_list()

        progress.stop()
        status_var.set("Generation complete ✓")

        result_label.config(
            text=f"Saved:\n{output_path}"
        )

        messagebox.showinfo(
            "Success",
            f"Music generated successfully!\n\n{output_path}"
        )

    except Exception as e:
        progress.stop()
        status_var.set("Error")
        messagebox.showerror("Error", str(e))


def start_generation():
    threading.Thread(
        target=generate_music,
        daemon=True
    ).start()


# ==========================
# Window
# ==========================

root = tk.Tk()
root.title("AI Music Generator")
root.geometry("600x650")
root.configure(bg="#121212")
root.resizable(False, False)
# ==========================
# Styles
# ==========================

style = ttk.Style()
style.theme_use("clam")

style.configure(
    "Dark.TCombobox",
    fieldbackground="#1f1f1f",
    background="#1f1f1f",
    foreground="white"
)

# ==========================
# Header
# ==========================

title = tk.Label(
    root,
    text="🎵 AI Music Generator",
    bg="#121212",
    fg="white",
    font=("Segoe UI", 22, "bold")
)
title.pack(pady=(25, 5))

subtitle = tk.Label(
    root,
    text="Generate mood-based music using your trained neural network",
    bg="#121212",
    fg="#aaaaaa",
    font=("Segoe UI", 10)
)
subtitle.pack()

# ==========================
# Card Frame
# ==========================

card = tk.Frame(
    root,
    bg="#1e1e1e",
    bd=0
)
card.pack(
    padx=20,
    pady=10,
    fill="both",
    expand=True
)

# Mood label

tk.Label(
    card,
    text="Choose Mood",
    bg="#1e1e1e",
    fg="white",
    font=("Segoe UI", 12, "bold")
).pack(pady=(20, 8))

# Dropdown

mood_var = tk.StringVar()

mood_choices = list(MOOD_DISPLAY.values())

mood_map = {
    value: key
    for key, value in MOOD_DISPLAY.items()
}

combo = ttk.Combobox(
    card,
    textvariable=mood_var,
    values=mood_choices,
    state="readonly",
    width=25,
    style="Dark.TCombobox"
)

combo.current(0)
combo.pack(pady=5)

# Description

description_label = tk.Label(
    card,
    text="",
    bg="#1e1e1e",
    fg="#bbbbbb",
    font=("Segoe UI", 10)
)
description_label.pack(pady=10)

def update_description(event=None):
    mood_key = mood_map[mood_var.get()]
    description_label.config(
        text=MOOD_PROFILES[mood_key]["description"]
    )

combo.bind("<<ComboboxSelected>>", update_description)
update_description()

# Generate button

generate_button = tk.Button(
    card,
    text="Generate Music",
    command=start_generation,
    bg="#00c853",
    fg="white",
    activebackground="#00e676",
    activeforeground="white",
    font=("Segoe UI", 12, "bold"),
    relief="flat",
    padx=20,
    pady=10,
    cursor="hand2"
)

generate_button.pack(pady=8)

# Progress bar

progress = ttk.Progressbar(
    card,
    mode="indeterminate",
    length=350
)
progress.pack(pady=10)

# Status

status_var = tk.StringVar(value="Ready")

status_label = tk.Label(
    card,
    textvariable=status_var,
    bg="#1e1e1e",
    fg="#03dac6",
    font=("Segoe UI", 10)
)
status_label.pack(pady=5)

# Result

result_label = tk.Label(
    card,
    text="",
    bg="#1e1e1e",
    fg="white",
    font=("Consolas", 10)
)
result_label.pack(pady=4)

# ==========================
# Music Library
# ==========================

library_title = tk.Label(
    card,
    text="🎼 Generated Songs",
    bg="#1e1e1e",
    fg="white",
    font=("Segoe UI", 12, "bold")
)

library_title.pack(pady=(20, 5))

list_frame = tk.Frame(
    card,
    bg="#1e1e1e"
)

list_frame.pack(
    pady=5
)

scrollbar = tk.Scrollbar(list_frame)

song_list = tk.Listbox(
    list_frame,
    height=6,
    width=55,
    bg="#252525",
    fg="white",
    selectbackground="#00c853",
    selectforeground="white",
    borderwidth=0,
    font=("Consolas", 10),
    yscrollcommand=scrollbar.set
)

scrollbar.config(
    command=song_list.yview
)

song_list.pack(
    side="left"
)

scrollbar.pack(
    side="right",
    fill="y"
)

library_buttons = tk.Frame(
    card,
    bg="#1e1e1e"
)

library_buttons.pack(pady=10)

play_btn = tk.Button(
    library_buttons,
    text="▶ Play Selected",
    command=play_selected_song,
    bg="#2196f3",
    fg="white",
    relief="flat",
    padx=15,
    pady=6,
    cursor="hand2"
)

play_btn.grid(
    row=0,
    column=0,
    padx=5
)

refresh_btn = tk.Button(
    library_buttons,
    text="🔄 Refresh",
    command=refresh_song_list,
    bg="#424242",
    fg="white",
    relief="flat",
    padx=15,
    pady=6,
    cursor="hand2"
)

refresh_btn.grid(
    row=0,
    column=1,
    padx=5
)

refresh_song_list()
print(root.winfo_reqheight())
print(root.winfo_reqwidth())
root.mainloop()