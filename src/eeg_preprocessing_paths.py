from __future__ import annotations

from pathlib import Path

from src.eeg_preprocessing_types import REST_CONDITIONS


def find_rest_vhdrs(data_root: str | Path = "data/ds004796") -> list[Path]:
    """Find downloaded BIDS resting-state BrainVision header files."""
    return sorted(Path(data_root).glob("sub-*/eeg/sub-*_task-rest_eeg.vhdr"))


def subject_id_from_vhdr(vhdr_path: str | Path) -> str:
    """Extract a BIDS subject id such as 'sub-01' from a rest EEG path."""
    path = Path(vhdr_path)
    for part in path.parts:
        if part.startswith("sub-"):
            return part
    return path.name.split("_")[0]


def subject_output_dir(output_dir: str | Path, subject_id: str) -> Path:
    """Return the processed EEG output directory for one subject."""
    return Path(output_dir) / subject_id / "eeg"


def expected_subject_outputs(output_dir: str | Path, subject_id: str) -> list[Path]:
    """Return the files expected when one subject has finished preprocessing."""
    out_dir = subject_output_dir(output_dir, subject_id)
    return [
        out_dir / f"{subject_id}_task-rest_{condition}_clean-epo.fif"
        for condition in REST_CONDITIONS
    ] + [
        out_dir / f"{subject_id}_task-rest_prep_qc.tsv",
        out_dir / f"{subject_id}_task-rest_ica_qc.tsv",
        out_dir / f"{subject_id}_task-rest_epoch_qc.tsv",
    ]


def subject_preprocessing_complete(output_dir: str | Path, subject_id: str) -> bool:
    """Return True if all expected saved outputs exist for one subject."""
    return all(path.exists() for path in expected_subject_outputs(output_dir, subject_id))


def get_completed_subject_ids(output_dir: str | Path = "data/processed/eeg") -> list[str]:
    """Find subjects with complete saved preprocessing outputs."""
    output_dir = Path(output_dir)
    subject_ids = sorted(path.name for path in output_dir.glob("sub-*") if path.is_dir())
    return [
        subject_id
        for subject_id in subject_ids
        if subject_preprocessing_complete(output_dir, subject_id)
    ]
