from __future__ import annotations

from importlib import util
from pathlib import Path

import mne
import pandas as pd

import src.eeg_feature_config as cfg
from src import eeg_preprocessing


def dependency_table() -> pd.DataFrame:
    """Return availability of required and optional feature-extraction packages."""
    packages = {
        "mne": "core EEG I/O and spectral estimation",
        "numpy": "numerical arrays",
        "pandas": "feature tables",
        "scipy": "signal summaries and integration",
        "mne_connectivity": "connectivity matrices",
        "specparam": "aperiodic / 1/f spectral parameterisation",
        "antropy": "entropy and fractal-complexity features",
        "pycrostates": "microstate clustering and backfitting",
    }
    return pd.DataFrame(
        [
            {
                "package": package,
                "available": util.find_spec(package) is not None,
                "purpose": purpose,
            }
            for package, purpose in packages.items()
        ]
    )


def feature_family_table() -> pd.DataFrame:
    """Return a plain-language summary of the feature families in this notebook."""
    return pd.DataFrame(
        [
            {
                "family": "Spectral power",
                "what_it_summarises": "How EEG power is distributed across frequency bands.",
                "main_metrics": "absolute power, relative power, regional power, peak alpha frequency, theta/beta ratio",
                "interpretation": "Higher values mean stronger activity in that band or region; relative power controls for total 1-40 Hz power.",
            },
            {
                "family": "Aperiodic / 1/f",
                "what_it_summarises": "The broadband background shape of the power spectrum, separated from narrow oscillatory peaks.",
                "main_metrics": "aperiodic offset, aperiodic exponent, oscillatory peak frequency/power/bandwidth",
                "interpretation": "The exponent reflects spectral slope; peak metrics describe rhythmic components after modelling the background.",
            },
            {
                "family": "Time-domain",
                "what_it_summarises": "Basic properties of the cleaned EEG waveform.",
                "main_metrics": "standard deviation, peak-to-peak amplitude, line length, skew, kurtosis, Hjorth parameters",
                "interpretation": "Useful signal summaries and QC-adjacent features; large amplitudes can reflect neural signal or residual artifact.",
            },
            {
                "family": "Connectivity",
                "what_it_summarises": "Synchronisation between EEG channels within each frequency band.",
                "main_metrics": "mean wPLI, standard deviation of wPLI",
                "interpretation": "wPLI reduces zero-lag volume-conduction effects; with 2-second epochs this notebook estimates theta and above, not delta.",
            },
            {
                "family": "Graph theory",
                "what_it_summarises": "Network organisation after thresholding the connectivity matrix.",
                "main_metrics": "density, degree, strength, clustering, path length, efficiency, small-world sigma",
                "interpretation": "These compress pairwise connectivity into network-level summaries of local clustering and network integration.",
            },
            {
                "family": "Complexity",
                "what_it_summarises": "Irregularity and fractal structure of the resting EEG signal.",
                "main_metrics": "permutation entropy, spectral entropy, Higuchi fractal dimension",
                "interpretation": "Higher entropy generally means less predictable signal structure.",
            },
            {
                "family": "Microstates",
                "what_it_summarises": "Short-lived, recurring scalp topographies and their transitions.",
                "main_metrics": "duration, occurrence, coverage, transition probabilities, global explained variance",
                "interpretation": "Fit templates on training subjects only, then backfit held-out subjects to avoid leakage.",
            },
        ]
    )


def parse_epoch_path(path: Path) -> dict[str, str | Path]:
    """Parse subject id and rest condition from a cleaned epoch path."""
    subject_id = eeg_preprocessing.subject_id_from_vhdr(path)
    if "eyes_open" in path.name:
        condition = "eyes_open"
    elif "eyes_closed" in path.name:
        condition = "eyes_closed"
    else:
        condition = "unknown"
    return {"subject_id": subject_id, "condition": condition, "path": path}


def find_clean_epoch_files(processed_eeg_dir: str | Path) -> pd.DataFrame:
    """Find cleaned resting-state epoch files saved by the preprocessing notebook."""
    processed_eeg_dir = Path(processed_eeg_dir)
    epoch_paths = sorted(processed_eeg_dir.glob("sub-*/eeg/*_clean-epo.fif"))
    return pd.DataFrame([parse_epoch_path(path) for path in epoch_paths])


def load_epochs(path: str | Path) -> mne.Epochs:
    """Load one cleaned Epochs FIF file."""
    return mne.read_epochs(path, preload=True, verbose=False)


def summarize_epoch_files(epoch_index: pd.DataFrame) -> pd.DataFrame:
    """Summarize available cleaned EEG per subject and condition."""
    rows = []
    for _, row in epoch_index.iterrows():
        epochs = load_epochs(row["path"])
        eeg_epochs = epochs.copy().pick("eeg", exclude="bads")
        rows.append(
            {
                "subject_id": row["subject_id"],
                "condition": row["condition"],
                "n_epochs": len(epochs),
                "n_channels": len(eeg_epochs.ch_names),
                "sfreq": float(epochs.info["sfreq"]),
                "duration_minutes": len(epochs) * (epochs.tmax - epochs.tmin) / 60,
            }
        )
    return pd.DataFrame(rows)


def available_channels(epochs: mne.Epochs, requested: list[str]) -> list[str]:
    """Return requested channels present in the epochs object."""
    return [ch for ch in requested if ch in epochs.ch_names]


def make_regions_from_prefixes(
    channel_names: list[str],
    region_prefixes: dict[str, tuple[str, ...]],
) -> dict[str, list[str]]:
    """Assign channel names to broad regions using ordered prefix rules."""
    assigned: set[str] = set()
    regions: dict[str, list[str]] = {}
    for region, prefixes in region_prefixes.items():
        matches = [
            ch
            for ch in channel_names
            if ch not in assigned and any(ch.startswith(prefix) for prefix in prefixes)
        ]
        regions[region] = matches
        assigned.update(matches)
    return regions


def region_channel_table(epochs: mne.Epochs) -> pd.DataFrame:
    """Summarize how many good EEG channels are assigned to each region."""
    eeg_channels = epochs.copy().pick("eeg", exclude="bads").ch_names
    assigned_channels = set()
    rows = []
    for region, requested_channels in cfg.REGIONS.items():
        present_channels = [ch for ch in requested_channels if ch in eeg_channels]
        assigned_channels.update(present_channels)
        rows.append(
            {
                "region": region,
                "n_channels": len(present_channels),
                "channels": ", ".join(present_channels),
            }
        )

    unassigned_channels = sorted(set(eeg_channels) - assigned_channels)
    rows.append(
        {
            "region": "unassigned",
            "n_channels": len(unassigned_channels),
            "channels": ", ".join(unassigned_channels),
        }
    )
    return pd.DataFrame(rows)


