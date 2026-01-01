from __future__ import annotations
from pathlib import Path
import numpy as np
from features import midi_to_pitch_class_histogram

def load_dataset(data_dir: str | Path = "data") -> tuple[np.ndarray, np.ndarray, list[str]]:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = Path(data_dir)

    if not data_dir.is_absolute():
        data_dir = project_root / data_dir

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    composers = sorted([p.name for p in data_dir.iterdir() if p.is_dir()])

    X_list = []
    y_list = []

    for idx, composer in enumerate(composers):
        composer_dir = data_dir / composer
        midi_paths = list(composer_dir.glob("*.mid")) + list(composer_dir.glob("*.midi"))

        for mp in midi_paths:
            x = midi_to_pitch_class_histogram(mp)
            if x.sum() == 0:
                continue
            X_list.append(x)
            y_list.append(idx)

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype = np.int64)
    return X, y, composers

if __name__ == "__main__":
    load_dataset("data")
