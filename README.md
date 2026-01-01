# ComposerID (WIP)

Classifies the composer of a MIDI file based on note distribution using a PyTorch neural net.

## How to use
### 1. Setup
Create virtual environment and install dependencies (requirements.txt)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Dataset format (Upload MIDI files like this)
```text
data/
  composer1/
    file1.mid
    file2.mid
  composer2/
    file1.mid
    file2.mid
```

### 3. Run train.py from project root
```bash
python src/train.py
```

## Project structure
- `src/train.py` – training and validation loop
- `src/build_dataset.py` – dataset loading and preprocessing
- `src/features.py` – MIDI feature extraction
- `data/` – MIDI files organized by composer
- `artifacts/` – saved model checkpoints

## Planned updates
- Implement more schemes for classification beyond pitch distribution (e.g. rhythm, harmony)
