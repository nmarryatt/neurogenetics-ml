from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

from src.eeg_preprocessing_paths import (
    expected_subject_outputs,
    find_rest_vhdrs,
    subject_id_from_vhdr,
    subject_output_dir,
    subject_preprocessing_complete,
)


def _read_subject_qc(output_dir: str | Path, subject_id: str, qc_name: str) -> pd.DataFrame | None:
    """Read one per-subject QC file if it exists."""
    qc_path = subject_output_dir(output_dir, subject_id) / f"{subject_id}_task-rest_{qc_name}_qc.tsv"
    if not qc_path.exists():
        return None
    return pd.read_csv(qc_path, sep="\t")


def rebuild_rest_preprocessing_qc(
    output_dir: str | Path = "data/processed/eeg",
    *,
    data_root: str | Path | None = "data/ds004796",
) -> dict[str, pd.DataFrame]:
    """Rebuild aggregate preprocessing QC tables from saved per-subject outputs.

    This is useful after a kernel restart because it does not depend on in-memory
    variables from the original batch run.
    """
    output_dir = Path(output_dir)
    if data_root is not None:
        expected_subject_ids = [
            subject_id_from_vhdr(path) for path in find_rest_vhdrs(data_root)
        ]
    else:
        expected_subject_ids = sorted(
            path.name for path in output_dir.glob("sub-*") if path.is_dir()
        )

    run_rows = []
    qc_tables: dict[str, list[pd.DataFrame]] = {
        "prep": [],
        "ica": [],
        "epoch": [],
    }

    for subject_id in expected_subject_ids:
        complete = subject_preprocessing_complete(output_dir, subject_id)
        out_dir = subject_output_dir(output_dir, subject_id)
        any_outputs = out_dir.exists() and any(out_dir.glob("*"))
        if complete:
            status = "ok"
            error = ""
        elif any_outputs:
            status = "partial"
            missing = [
                path.name
                for path in expected_subject_outputs(output_dir, subject_id)
                if not path.exists()
            ]
            error = "Missing outputs: " + ", ".join(missing)
        else:
            status = "missing"
            error = ""
        run_rows.append({"subject_id": subject_id, "status": status, "error": error})

        for qc_name in qc_tables:
            qc = _read_subject_qc(output_dir, subject_id, qc_name)
            if qc is not None:
                qc_tables[qc_name].append(qc)

    run_qc = pd.DataFrame(run_rows, columns=["subject_id", "status", "error"])
    prep_qc = (
        pd.concat(qc_tables["prep"], ignore_index=True)
        if qc_tables["prep"]
        else pd.DataFrame()
    )
    ica_qc = (
        pd.concat(qc_tables["ica"], ignore_index=True)
        if qc_tables["ica"]
        else pd.DataFrame()
    )
    epoch_qc = (
        pd.concat(qc_tables["epoch"], ignore_index=True)
        if qc_tables["epoch"]
        else pd.DataFrame()
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    run_qc.to_csv(output_dir / "rest_preprocessing_run_qc.tsv", sep="\t", index=False)
    prep_qc.to_csv(output_dir / "rest_preprocessing_prep_qc.tsv", sep="\t", index=False)
    ica_qc.to_csv(output_dir / "rest_preprocessing_ica_qc.tsv", sep="\t", index=False)
    epoch_qc.to_csv(output_dir / "rest_preprocessing_epoch_qc.tsv", sep="\t", index=False)

    return {
        "run_qc": run_qc,
        "prep_qc": prep_qc,
        "ica_qc": ica_qc,
        "epoch_qc": epoch_qc,
    }


def parse_saved_list(value) -> list:
    """Parse list-like values stored as strings in QC TSV files."""
    if isinstance(value, list):
        return value
    if pd.isna(value) or value == "":
        return []
    try:
        parsed = ast.literal_eval(str(value))
        return parsed if isinstance(parsed, list) else [parsed]
    except (ValueError, SyntaxError):
        return [str(value)]


def make_qc_review_tables(
    run_qc: pd.DataFrame,
    prep_qc: pd.DataFrame,
    ica_qc: pd.DataFrame,
    epoch_qc: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build review-friendly preprocessing QC tables."""
    status_summary = (
        run_qc["status"]
        .value_counts(dropna=False)
        .rename_axis("status")
        .to_frame("n_subjects")
    )
    problem_subjects = run_qc.loc[run_qc["status"] != "ok"].copy()

    prep_review = prep_qc.copy()
    prep_review["still_noisy_channels_list"] = prep_review[
        "still_noisy_channels"
    ].apply(parse_saved_list)
    prep_review["interpolated_channels_list"] = prep_review[
        "interpolated_channels"
    ].apply(parse_saved_list)

    prep_most_noisy = prep_review.sort_values(
        ["n_still_noisy_channels", "n_interpolated_channels"],
        ascending=False,
    )[
        [
            "subject_id",
            "condition",
            "n_still_noisy_channels",
            "still_noisy_channels",
            "n_interpolated_channels",
            "interpolated_channels",
        ]
    ]

    prep_still_noisy_channels_long = (
        prep_review[["subject_id", "condition", "still_noisy_channels_list"]]
        .explode("still_noisy_channels_list")
        .dropna(subset=["still_noisy_channels_list"])
        .rename(columns={"still_noisy_channels_list": "channel"})
    )
    prep_still_noisy_channels_long = prep_still_noisy_channels_long.loc[
        prep_still_noisy_channels_long["channel"] != ""
    ]

    prep_still_noisy_channel_frequency = (
        prep_still_noisy_channels_long["channel"]
        .value_counts()
        .rename_axis("channel")
        .to_frame("n_subject_conditions")
    )

    ica_compact = ica_qc.drop(columns=["icalabel_summary"], errors="ignore").copy()
    ica_most_removed = ica_compact.sort_values(
        "n_excluded_components",
        ascending=False,
    )

    epoch_review = epoch_qc.copy()
    epoch_review["excluded_bad_channels_list"] = epoch_review[
        "excluded_bad_channels"
    ].apply(parse_saved_list)

    epoch_most_rejected = epoch_review.sort_values(
        "percent_epochs_dropped",
        ascending=False,
    )[
        [
            "subject_id",
            "condition",
            "n_epochs_before_rejection",
            "n_epochs_after_rejection",
            "n_epochs_dropped",
            "percent_epochs_dropped",
            "excluded_bad_channels",
        ]
    ]

    epoch_excluded_channels_long = (
        epoch_review[
            [
                "subject_id",
                "condition",
                "percent_epochs_dropped",
                "excluded_bad_channels_list",
            ]
        ]
        .explode("excluded_bad_channels_list")
        .dropna(subset=["excluded_bad_channels_list"])
        .rename(columns={"excluded_bad_channels_list": "channel"})
    )
    epoch_excluded_channels_long = epoch_excluded_channels_long.loc[
        epoch_excluded_channels_long["channel"] != ""
    ]

    return {
        "status_summary": status_summary,
        "problem_subjects": problem_subjects,
        "prep_most_noisy": prep_most_noisy,
        "prep_still_noisy_channel_frequency": prep_still_noisy_channel_frequency,
        "prep_still_noisy_channels_long": prep_still_noisy_channels_long,
        "ica_compact": ica_compact,
        "ica_most_removed": ica_most_removed,
        "epoch_most_rejected": epoch_most_rejected,
        "epoch_excluded_channels_long": epoch_excluded_channels_long,
    }


def save_qc_review_tables(
    qc_review_tables: dict[str, pd.DataFrame],
    output_dir: str | Path = "data/processed/eeg",
) -> Path:
    """Save review-friendly QC tables to disk."""
    qc_review_dir = Path(output_dir) / "qc_review"
    qc_review_dir.mkdir(parents=True, exist_ok=True)
    for name, table in qc_review_tables.items():
        table.to_csv(qc_review_dir / f"{name}.tsv", sep="\t", index=True)
    return qc_review_dir

