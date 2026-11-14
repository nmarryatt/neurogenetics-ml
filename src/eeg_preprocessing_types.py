from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mne
import pandas as pd
from mne.preprocessing import ICA


Condition = Literal["eyes_open", "eyes_closed"]
REST_CONDITIONS: tuple[Condition, Condition] = ("eyes_open", "eyes_closed")

DEFAULT_PREP_PARAMS = {
    "ref_chs": "eeg",
    "reref_chs": "eeg",
    "line_freqs": [],
    "max_iterations": 4,
}

DEFAULT_ARTIFACT_THRESHOLDS = {
    "eye blink": 0.85,
    "muscle artifact": 0.85,
    "heart beat": 0.85,
    "line noise": 0.85,
    "channel noise": 0.85,
}


@dataclass
class RestPreprocessingResult:
    """Outputs and QC summaries from one subject's resting-state EEG preprocessing."""

    subject_id: str
    vhdr_path: Path
    markers: dict[str, float]
    prep_qc: pd.DataFrame
    ica_qc: pd.DataFrame
    epoch_qc: pd.DataFrame
    epochs: dict[Condition, mne.Epochs]
    raw_clean: dict[Condition, mne.io.BaseRaw]
    icas: dict[Condition, ICA]
