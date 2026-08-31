"""
TASK 3 (LITE VERSION): Music Generation without TensorFlow
------------------------------------------------------------------
The full LSTM pipeline (prepare_data.py -> train_model.py -> generate_music.py)
requires TensorFlow, which is a large dependency and can be slow/impractical
to install in some environments.

This lite version implements the SAME task using a Markov Chain model
instead of an LSTM — it still "learns music patterns" from MIDI data and
generates new sequences, but trains instantly and only needs music21 + numpy.

Use this if you want to see working, playable output immediately, or don't
want to install TensorFlow.

HOW TO RUN:
    pip install -r requirements_lite.txt
    python prepare_data.py          # creates notes.pkl (auto-generates sample MIDI if needed)
    python generate_music_lite.py   # trains Markov model + generates music instantly
"""

import pickle
import random
import os
from collections import defaultdict

from music21 import instrument, note, chord, stream

NOTES_FILE = "notes.pkl"
OUTPUT_FILE = "generated_output_lite.mid"
NUM_NOTES_TO_GENERATE = 100
ORDER = 2  # how many previous notes the model looks at (Markov order)


def build_markov_model(notes, order=ORDER):
    """
    Build an N-order Markov chain: maps a tuple of the previous `order`
    notes to a list of possible 'next notes' seen in the training data.
    This is how the model 'learns music patterns' in this lite version.
    """
    model = defaultdict(list)
    for i in range(len(notes) - order):
        state = tuple(notes[i:i + order])
        next_note = notes[i + order]
        model[state].append(next_note)
    return model


def generate_sequence(model, notes, order=ORDER, length=NUM_NOTES_TO_GENERATE):
    start_idx = random.randint(0, len(notes) - order - 1)
    sequence = list(notes[start_idx:start_idx + order])

    for _ in range(length):
        state = tuple(sequence[-order:])
        choices = model.get(state)
        if not choices:
            # Backoff: if we've wandered into an unseen state, jump to a
            # random known state to keep generating instead of stopping.
            state = random.choice(list(model.keys()))
            choices = model[state]
            sequence.extend(state)
        next_note = random.choice(choices)
        sequence.append(next_note)

    return sequence[:length]


def create_midi(prediction_output, out_path=OUTPUT_FILE):
    offset = 0
    output_notes = []

    for pattern in prediction_output:
        if ("." in pattern) or pattern.isdigit():
            notes_in_chord = pattern.split(".")
            chord_notes = []
            for current_note in notes_in_chord:
                new_note = note.Note(int(current_note))
                new_note.storedInstrument = instrument.Piano()
                chord_notes.append(new_note)
            new_chord = chord.Chord(chord_notes)
            new_chord.offset = offset
            output_notes.append(new_chord)
        else:
            new_note = note.Note(pattern)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)

        offset += 0.5

    midi_stream = stream.Stream(output_notes)
    midi_stream.write("midi", fp=out_path)
    print(f"✅ Generated music saved to '{out_path}'")


def main():
    if not os.path.exists(NOTES_FILE):
        print(f"'{NOTES_FILE}' not found. Run `python prepare_data.py` first.")
        return

    with open(NOTES_FILE, "rb") as f:
        notes = pickle.load(f)

    print(f"Loaded {len(notes)} notes/chords.")
    print(f"Building order-{ORDER} Markov model (this is our 'trained model')...")
    model = build_markov_model(notes, order=ORDER)
    print(f"  Model has {len(model)} learned states.")

    print(f"Generating {NUM_NOTES_TO_GENERATE} new notes...")
    generated = generate_sequence(model, notes, order=ORDER, length=NUM_NOTES_TO_GENERATE)

    create_midi(generated)


if __name__ == "__main__":
    main()
