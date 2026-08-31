"""
TASK 3: Music Generation with AI — Model Training
------------------------------------------------------
✔ Builds a deep learning model (LSTM, via TensorFlow/Keras) to learn music patterns
✔ Trains the model on the preprocessed note sequences

HOW TO RUN:
    pip install -r requirements.txt
    python prepare_data.py     # if you haven't already
    python train_model.py
"""

import pickle
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Activation, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.utils import to_categorical

NOTES_FILE = "notes.pkl"
SEQUENCE_LENGTH = 16
MODEL_OUT = "music_model.h5"
MAPPING_OUT = "note_mappings.pkl"


def prepare_sequences(notes, sequence_length=SEQUENCE_LENGTH):
    pitch_names = sorted(set(notes))
    note_to_int = {note_: number for number, note_ in enumerate(pitch_names)}
    int_to_note = {number: note_ for note_, number in note_to_int.items()}

    network_input = []
    network_output = []

    for i in range(len(notes) - sequence_length):
        seq_in = notes[i:i + sequence_length]
        seq_out = notes[i + sequence_length]
        network_input.append([note_to_int[n] for n in seq_in])
        network_output.append(note_to_int[seq_out])

    n_patterns = len(network_input)
    n_vocab = len(pitch_names)

    X = np.reshape(network_input, (n_patterns, sequence_length, 1))
    X = X / float(n_vocab)  # normalize
    y = to_categorical(network_output, num_classes=n_vocab)

    return X, y, note_to_int, int_to_note, n_vocab


def build_model(input_shape, n_vocab):
    model = Sequential([
        LSTM(256, input_shape=input_shape, return_sequences=True),
        Dropout(0.3),
        LSTM(256, return_sequences=True),
        Dropout(0.3),
        LSTM(256),
        BatchNormalization(),
        Dense(128),
        Activation("relu"),
        Dropout(0.3),
        Dense(n_vocab),
        Activation("softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    return model


def main(epochs=50, batch_size=32):
    print("Loading preprocessed notes...")
    with open(NOTES_FILE, "rb") as f:
        notes = pickle.load(f)

    if len(notes) < SEQUENCE_LENGTH + 1:
        raise ValueError(
            f"Not enough notes ({len(notes)}) to build sequences of length "
            f"{SEQUENCE_LENGTH}. Add more MIDI files or reduce SEQUENCE_LENGTH."
        )

    print(f"Preparing sequences (length={SEQUENCE_LENGTH})...")
    X, y, note_to_int, int_to_note, n_vocab = prepare_sequences(notes)
    print(f"  {X.shape[0]} training sequences, vocabulary size = {n_vocab}")

    with open(MAPPING_OUT, "wb") as f:
        pickle.dump({"note_to_int": note_to_int, "int_to_note": int_to_note,
                     "n_vocab": n_vocab, "sequence_length": SEQUENCE_LENGTH}, f)

    print("Building LSTM model...")
    model = build_model((X.shape[1], X.shape[2]), n_vocab)
    model.summary()

    checkpoint = ModelCheckpoint(
        MODEL_OUT, monitor="loss", verbose=1, save_best_only=True, mode="min"
    )

    print(f"\nTraining for {epochs} epochs...")
    model.fit(X, y, epochs=epochs, batch_size=batch_size, callbacks=[checkpoint])

    model.save(MODEL_OUT)
    print(f"\n✅ Model trained and saved to '{MODEL_OUT}'")


if __name__ == "__main__":
    main()
