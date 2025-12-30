from __future__ import annotations
from pathlib import Path
import numpy as np
import pretty_midi

# Purpose: Turns MIDI file into 12 numbers
# 12 numbers: proportions of pitch classes

def midi_to_pitch_class_histogram(midi_path: str | Path) -> np.ndarray:
    midi_path = Path(midi_path)

    try:
        pm = pretty_midi.PrettyMIDI(str(midi_path))
    except Exception as e:
        # Bad/corrupt/non-MIDI file; signal "skip me" by returning zeros
        # (Optional) print a short message:
        print(f"[WARN] Skipping unreadable MIDI: {midi_path.name} ({type(e).__name__}: {e})")
        return np.zeros(12, dtype=np.float32)

    counts = np.zeros(12, dtype=np.float32)

    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for note in inst.notes:
            pc = note.pitch % 12
            counts[pc] += 1.0

    total = counts.sum()
    if total > 0:
        counts /= total # normalize
    return counts
