"""
TASK 3: Music Generation with AI — Generate New Music
------------------------------------------------------------
✔ Converts generated sequences back into MIDI and saves them as audio

Loads the trained LSTM model + note mappings, generates a brand-new note
sequence by sampling from the model's predictions, and writes it out as a
playable .mid file.

HOW TO RUN:
    python generate_music.py
    (produces "generated_output.mid" — open it with any MIDI player,
     GarageBand, VLC, or import into a DAW)
"""

import pickle
import numpy as np

from tensorflow.keras.models import load_model
from music21 import instrument, note, chord, stream

MODEL_FILE = "music_model.h5"
MAPPING_FILE = "note_mappings.pkl"
OUTPUT_FILE = "generated_output.mid"
NUM_NOTES_TO_GENERATE = 200


def generate_notes(model, network_input, int_to_note, n_vocab, num_notes=NUM_NOTES_TO_GENERATE):
    start = np.random.randint(0, len(network_input) - 1)
    pattern = list(network_input[start])
    prediction_output = []

    for _ in range(num_notes):
        prediction_input = np.reshape(pattern, (1, len(pattern), 1))
        prediction_input = prediction_input / float(n_vocab)

        prediction = model.predict(prediction_input, verbose=0)

        # Sample from the probability distribution (adds musical variety
        # instead of always picking the single most likely note)
        index = np.random.choice(len(prediction[0]), p=prediction[0])

        result = int_to_note[index]
        prediction_output.append(result)

        pattern.append(index)
        pattern = pattern[1:]

    return prediction_output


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
    print("Loading trained model and mappings...")
    model = load_model(MODEL_FILE)
    with open(MAPPING_FILE, "rb") as f:
        mappings = pickle.load(f)

    int_to_note = mappings["int_to_note"]
    note_to_int = mappings["note_to_int"]
    n_vocab = mappings["n_vocab"]
    sequence_length = mappings["sequence_length"]

    with open("notes.pkl", "rb") as f:
        notes = pickle.load(f)

    network_input = []
    for i in range(len(notes) - sequence_length):
        seq_in = notes[i:i + sequence_length]
        network_input.append([note_to_int[n] for n in seq_in])

    print(f"Generating {NUM_NOTES_TO_GENERATE} notes...")
    prediction_output = generate_notes(model, network_input, int_to_note, n_vocab)

    create_midi(prediction_output)


if __name__ == "__main__":
    main()
