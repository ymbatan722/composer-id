from __future__ import annotations
from pathlib import Path
import numpy as np
from features import midi_to_pitch_class_histogram

def load_dataset(data_dir: str = "data"):
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / data_dir

    composers = sorted([p.name for p in data_dir.iterdir() if p.is_dir()])

    X_list = [] # 12-number lists from midi_to_pitch_class_histogram
    y_list = [] # Number identifying which composer

    for idx, composer in enumerate(composers):
        midi_paths = list((data_dir / composer).glob("*.mid")) + list((data_dir / composer).glob("*.midi"))
        print(f"{composer}: {len(midi_paths)} files")

        for mp in midi_paths:
            x = midi_to_pitch_class_histogram(mp) # Gets 12-number arrays
            if x.sum() == 0:
                continue
            X_list.append(x)
            y_list.append(idx)

    X = np.stack(X_list, axis = 0) # axis = build table downward, one song per row
    y = np.array(y_list, dtype = np.int64) # dtype = stored as 64-bit integers.

    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Example x:", X[0])

    return X, y, composers

if __name__ == "__main__":
    import os
    print("CWD:", os.getcwd())
    load_dataset("data")
