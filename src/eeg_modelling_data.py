from __future__ import annotations

import pandas as pd

from src.eeg_modelling_constants import BASE_METADATA_COLS, ID_COLS


def make_subject_level_datasets(
    features_long: pd.DataFrame,
    *,
    include_precomputed_microstates: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, list[str]]]:
    """Create subject-level tables, excluding precomputed microstates by default.

    Cohort-level templates learned before CV include validation participants.
    Such features must not enter primary CV comparisons, including the combined
    condition table. Opt in only for explicitly exploratory analyses; this flag
    does not make precomputed microstates safe for cross-validation.
    """
    feature_cols = [
        col
        for col in features_long.columns
        if col not in ID_COLS and pd.api.types.is_numeric_dtype(features_long[col])
        and (include_precomputed_microstates or not col.startswith("microstate_"))
    ]
    subject_metadata = features_long[BASE_METADATA_COLS].drop_duplicates("subject_id")

    def condition_dataset(condition: str) -> pd.DataFrame:
        cols = BASE_METADATA_COLS + feature_cols
        out = features_long.loc[features_long["condition"] == condition, cols].copy()
        return out.drop_duplicates("subject_id").reset_index(drop=True)

    wide = features_long.pivot(index="subject_id", columns="condition", values=feature_cols)
    wide.columns = [f"{feature}_{condition}" for feature, condition in wide.columns]
    combined = subject_metadata.merge(wide.reset_index(), on="subject_id", how="inner")

    datasets = {
        "eyes_closed": condition_dataset("eyes_closed"),
        "eyes_open": condition_dataset("eyes_open"),
        "combined": combined,
    }
    feature_columns = {
        name: [col for col in df.columns if col not in ID_COLS and pd.api.types.is_numeric_dtype(df[col])]
        for name, df in datasets.items()
    }
    return datasets, feature_columns


def dataset_summary(datasets: dict[str, pd.DataFrame], feature_columns: dict[str, list[str]]) -> pd.DataFrame:
    """Summarize sample size and feature count for each modelling dataset."""
    return pd.DataFrame(
        [
            {
                "dataset": name,
                "n_subjects": df["subject_id"].nunique(),
                "n_train_subjects": df.loc[df["split"] == "train", "subject_id"].nunique(),
                "n_test_subjects": df.loc[df["split"] == "test", "subject_id"].nunique(),
                "n_features": len(feature_columns[name]),
            }
            for name, df in datasets.items()
        ]
    )


