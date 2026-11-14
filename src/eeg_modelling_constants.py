from __future__ import annotations


ID_COLS = {
    "subject_id",
    "condition",
    "n_epochs",
    "n_channels",
    "sfreq",
    "split",
    "cv_fold",
    "APOE_group",
    "PICALM_group",
    "APOE_risk_dosage",
    "PICALM_risk_dosage",
    "age",
    "sex",
    "education",
}

BASE_METADATA_COLS = [
    "subject_id",
    "split",
    "cv_fold",
    "APOE_group",
    "PICALM_group",
    "APOE_risk_dosage",
    "PICALM_risk_dosage",
    "age",
    "sex",
    "education",
]
