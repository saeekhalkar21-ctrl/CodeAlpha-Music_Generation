"""
TASK 3: Music Generation with AI — Data Preparation
--------------------------------------------------------
✔ Collects MIDI data to train the model
✔ Preprocesses the data into note sequences suitable for training

Reads every .midi/.mid file inside the `midi_songs/` folder, extracts the
notes and chords using music21, and saves the extracted sequence as
`notes.pkl` for the training script to use.

If no MIDI files are present, this script will generate a small set of
sample MIDI files first (simple scales/arpeggios) so the whole pipeline is
runnable end-to-end without requiring you to source your own dataset.

HOW TO RUN:
    pip install -r requirements.txt
    python prepare_data.py
"""

import glob
import pickle
import os

from music21 import converter, instrument, note, chord, stream, pitch


MIDI_DIR = "midi_songs"
NOTES_FILE = "notes.pkl"


def generate_sample_midi_files(n_files=5):
    """
    Creates a handful of simple sample MIDI files (scales/arpeggios in
    different keys) so the pipeline works out-of-the-box even if the user
    hasn't supplied their own MIDI dataset (e.g. classical/jazz MIDI files).
    """
    os.makedirs(MIDI_DIR, exist_ok=True)
    scales = [
        ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"],       # C major
        ["G4", "A4", "B4", "C5", "D5", "E5", "F#5", "G5"],       # G major
        ["A4", "B4", "C5", "D5", "E5", "F5", "G5", "A5"],        # A minor
        ["C4", "E4", "G4", "C5", "G4", "E4", "C4"],              # C arpeggio
        ["D4", "F#4", "A4", "D5", "A4", "F#4", "D4"],            # D arpeggio
    ]

    for i in range(n_files):
        s = stream.Stream()
        s.append(instrument.Piano())
        pattern = scales[i % len(scales)]
        for i2 in range(3):  # repeat pattern a few times for a longer sequence
            for p in pattern:
                n = note.Note(p)
                n.quarterLength = 0.5
                s.append(n)
            # add a chord every repetition for variety
            c = chord.Chord([pattern[0], pattern[2], pattern[4] if len(pattern) > 4 else pattern[-1]])
            c.quarterLength = 1.0
            s.append(c)
        out_path = os.path.join(MIDI_DIR, f"sample_{i+1}.mid")
        s.write("midi", fp=out_path)
        print(f"  Created sample MIDI: {out_path}")


def get_notes():
    """Extract notes and chords from all MIDI files in MIDI_DIR."""
    notes = []
    midi_files = glob.glob(os.path.join(MIDI_DIR, "*.mid")) + \
                 glob.glob(os.path.join(MIDI_DIR, "*.midi"))

    if not midi_files:
        print(f"No MIDI files found in '{MIDI_DIR}/'. Generating sample dataset...")
        generate_sample_midi_files()
        midi_files = glob.glob(os.path.join(MIDI_DIR, "*.mid"))

    print(f"Found {len(midi_files)} MIDI file(s). Extracting notes...")

    for file in midi_files:
        try:
            midi = converter.parse(file)
        except Exception as e:
            print(f"  Skipping {file}: {e}")
            continue

        parts = instrument.partitionByInstrument(midi)
        notes_to_parse = parts.parts[0].recurse() if parts else midi.flat.notes

        for element in notes_to_parse:
            if isinstance(element, note.Note):
                notes.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                notes.append(".".join(str(n) for n in element.normalOrder))

        print(f"  Processed {file}: {len(notes)} notes/chords so far")

    with open(NOTES_FILE, "wb") as f:
        pickle.dump(notes, f)

    print(f"\n✅ Saved {len(notes)} note/chord events to '{NOTES_FILE}'")
    return notes


if __name__ == "__main__":
    get_notes()
