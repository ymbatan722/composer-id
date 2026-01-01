"""
Feature extraction.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pretty_midi



def midi_to_pitch_class_histogram(midi_path: str | Path) -> np.ndarray:
    """Convert MIDI file into normalized 12-dimensional pitch-class histogram.

    Returns zero vector if file cannot be parsed or contains no pitched notes.
    """
    midi_path = Path(midi_path)

    try:
        pm = pretty_midi.PrettyMIDI(str(midi_path))
    except Exception as e:
        # Unreadable or invalid MIDI file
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
