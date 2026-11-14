from __future__ import annotations

from importlib import util
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from src.eeg_feature_connectivity import compute_connectivity_graph_features
from src.eeg_feature_spectral import (
    compute_aperiodic_features,
    compute_spectral_features,
    compute_time_domain_features,
)
from src.eeg_feature_tables import load_epochs


def compute_complexity_features(
    epochs: mne.Epochs,
    max_channels: int = 10,
) -> dict[str, float]:
    """Compute lightweight entropy and fractal features."""
    if util.find_spec("antropy") is None:
        return {}

    import antropy as ant

    data = epochs.copy().pick("eeg", exclude="bads").get_data()
    channel_data = data.mean(axis=0)[:max_channels]
    return {
        "complexity_perm_entropy_mean": float(
            np.mean([ant.perm_entropy(x, normalize=True) for x in channel_data])
        ),
        "complexity_spectral_entropy_mean": float(
            np.mean(
                [
                    ant.spectral_entropy(x, sf=epochs.info["sfreq"], normalize=True)
                    for x in channel_data
                ]
            )
        ),
        "complexity_higuchi_fd_mean": float(
            np.mean([ant.higuchi_fd(x) for x in channel_data])
        ),
    }


def compute_feature_groups(epochs: mne.Epochs) -> dict[str, dict[str, float]]:
    """Compute feature families separately for easier notebook inspection."""
    return {
        "spectral": compute_spectral_features(epochs),
        "time_domain": compute_time_domain_features(epochs),
        "aperiodic": compute_aperiodic_features(epochs),
        "complexity": compute_complexity_features(epochs),
        "connectivity_graph": compute_connectivity_graph_features(epochs, method="wpli"),
    }


def extract_epoch_file_features(row: pd.Series) -> dict[str, float | int | str]:
    """Extract all features for one row from the epoch index."""
    epochs = load_epochs(row["path"])
    eeg_epochs = epochs.copy().pick("eeg", exclude="bads")
    base = {
        "subject_id": row["subject_id"],
        "condition": row["condition"],
        "n_epochs": len(epochs),
        "n_channels": len(eeg_epochs.ch_names),
        "sfreq": float(epochs.info["sfreq"]),
    }
    features = {}
    for group_features in compute_feature_groups(epochs).values():
        features.update(group_features)
    return {**base, **features}


def extract_all_features(epoch_index: pd.DataFrame) -> pd.DataFrame:
    """Extract features for each cleaned epoch file."""
    feature_rows = []
    for _, row in epoch_index.iterrows():
        print(f"Extracting {row['subject_id']} {row['condition']}")
        feature_rows.append(extract_epoch_file_features(row))
    return pd.DataFrame(feature_rows)


def extract_features_resumable(
    epoch_index: pd.DataFrame,
    output_path: str | Path,
    *,
    subject_ids: list[str] | set[str] | None = None,
    run_all: bool = False,
) -> pd.DataFrame:
    """Extract features row-by-row, saving progress after each subject-condition file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    selected = epoch_index.copy()
    if subject_ids is not None:
        selected = selected.loc[selected["subject_id"].isin(set(subject_ids))].copy()

    existing = pd.DataFrame()
    completed_keys: set[tuple[str, str]] = set()
    if output_path.exists() and not run_all:
        existing = pd.read_csv(output_path, sep="\t")
        if {"subject_id", "condition"}.issubset(existing.columns):
            existing = existing.drop_duplicates(
                ["subject_id", "condition"],
                keep="last",
            )
            completed_keys = set(zip(existing["subject_id"], existing["condition"]))

    rows = [] if run_all else existing.to_dict("records")
    for _, row in selected.iterrows():
        key = (row["subject_id"], row["condition"])
        if key in completed_keys:
            print(f"Skipping existing {row['subject_id']} {row['condition']}")
            continue

        print(f"Extracting {row['subject_id']} {row['condition']}")
        rows.append(extract_epoch_file_features(row))
        pd.DataFrame(rows).to_csv(output_path, sep="\t", index=False)

    features = pd.DataFrame(rows)
    if not features.empty:
        features = features.sort_values(["subject_id", "condition"]).reset_index(drop=True)
        features.to_csv(output_path, sep="\t", index=False)
    return features


def save_features(features: pd.DataFrame, features_dir: str | Path) -> Path:
    """Save the feature table as a TSV file."""
    features_dir = Path(features_dir)
    features_dir.mkdir(parents=True, exist_ok=True)
    feature_path = features_dir / "rest_eeg_features.tsv"
    features.to_csv(feature_path, sep="\t", index=False)
    return feature_path


