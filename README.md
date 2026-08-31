# Task 3: Music Generation with AI

Trains a model on MIDI data and generates brand-new music sequences, saved
as playable `.mid` files.

Two versions are included:

| Version | Model | Dependencies | Speed |
|---|---|---|---|
| **Full** (`train_model.py` + `generate_music.py`) | Deep LSTM (TensorFlow/Keras) | `music21`, `tensorflow`, `numpy` | Slower (real training, minutes+) |
| **Lite** (`generate_music_lite.py`) | Markov Chain | `music21`, `numpy` only | Instant |

Use the **Lite** version if you want to see working output right away or
can't install TensorFlow. Use the **Full** version for a genuine deep-learning
model as described in the task brief.

## ✅ Features Implemented
- Collects MIDI music data to train the model (`midi_songs/` folder — sample
  files auto-generated if you don't supply your own dataset of
  classical/jazz MIDI files)
- Preprocesses data into note/chord sequences suitable for training (`prepare_data.py`)
- Builds a deep learning model — stacked LSTM layers with dropout & batch
  normalization (`train_model.py`)
- Trains the model on the dataset to learn music patterns
- Converts generated sequences back into MIDI and saves them as audio files

## 🚀 How to Run

### Option A — Full LSTM pipeline
```bash
pip install -r requirements.txt

python prepare_data.py     # Step 1: collect + preprocess MIDI into notes.pkl
python train_model.py      # Step 2: train the LSTM (adjust epochs in the script if needed)
python generate_music.py   # Step 3: generate new music -> generated_output.mid
```

### Option B — Lite / instant version (no TensorFlow needed)
```bash
pip install -r requirements_lite.txt

python prepare_data.py          # Step 1: collect + preprocess MIDI into notes.pkl
python generate_music_lite.py   # Step 2: train Markov model + generate -> generated_output_lite.mid
```

## 🎵 Playing the output
Open the generated `.mid` file with:
- Any DAW (GarageBand, FL Studio, Ableton, LMMS)
- VLC Media Player
- An online MIDI player (search "online midi player")
- Import it into MuseScore to see it as sheet music

## 📁 Files
| File | Purpose |
|---|---|
| `prepare_data.py` | Collects MIDI files, extracts notes/chords, saves `notes.pkl` |
| `train_model.py` | Builds & trains the LSTM deep learning model |
| `generate_music.py` | Loads trained LSTM model, generates & saves new MIDI |
| `generate_music_lite.py` | Markov-chain alternative — no TensorFlow required |
| `requirements.txt` | Dependencies for the full LSTM pipeline |
| `requirements_lite.txt` | Dependencies for the lite pipeline |

## Notes
- No MIDI dataset? `prepare_data.py` auto-generates a handful of simple
  sample MIDI files (scales/arpeggios) so the pipeline runs end-to-end. For
  real results, drop your own classical/jazz `.mid` files into `midi_songs/`
  (good free sources: `music21`'s built-in corpus, or public-domain MIDI
  archives) — more data = better-sounding generated music.
- `SEQUENCE_LENGTH` and `epochs` in `train_model.py` can be tuned; more
  epochs/data = more musically coherent output.
