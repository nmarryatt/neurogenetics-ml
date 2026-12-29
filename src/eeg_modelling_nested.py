"""Subject-level nested evaluation of a fixed set of EEG view/model candidates.

All previously explored participants may be used for internal validation. The
legacy train/test and cv_fold columns are deliberately not used. Candidate
feature sets and model parameters must be frozen before inspecting results.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.eeg_modelling_constants import ID_COLS


def _aligned_inputs(datasets, feature_columns, target_col, positive_label, negative_label):
    if not datasets or set(datasets) != set(feature_columns):
        raise ValueError("Provide matching, nonempty datasets and feature-column mappings.")
    aligned = {}
    reference = None
    for view in sorted(datasets):
        frame = datasets[view]
        if frame['subject_id'].isna().any() or frame['subject_id'].duplicated().any():
            raise ValueError(f"{view}: subject IDs must be nonmissing and unique.")
        frame = frame.set_index('subject_id').sort_index()
        labels = frame[target_col]
        if not labels.isin([negative_label, positive_label]).all():
            raise ValueError(f"{view}: missing or unrecognised target labels.")
        if reference is None:
            reference = labels
        elif not labels.equals(reference):
            raise ValueError("All views must contain identical subjects and target labels.")
        cols = feature_columns[view]
        if not cols or len(cols) != len(set(cols)):
            raise ValueError(f"{view}: provide nonempty, unique feature columns.")
        if any(c.startswith('microstate_') or c in ID_COLS or c == target_col for c in cols):
            raise ValueError("Primary nested CV excludes precomputed microstates and metadata predictors.")
        X = frame[cols]
        if not all(pd.api.types.is_numeric_dtype(X[c]) for c in cols):
            raise ValueError(f"{view}: predictors must be numeric.")
        if np.isinf(X.to_numpy(dtype=float)).any():
            raise ValueError(f"{view}: infinite predictors are not supported.")
        aligned[view] = X
    y = (reference == positive_label).astype(int)
    if y.nunique() != 2:
        raise ValueError("Both target classes are required.")
    return aligned, y


def _folds(y, n_splits, random_state):
    if n_splits < 2 or y.value_counts().min() < n_splits:
        raise ValueError("Each class must have at least n_splits participants.")
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True,
                               random_state=random_state).split(np.zeros(len(y)), y))


def _select_candidate(inputs, y, models, folds):
    if not models:
        raise ValueError("At least one model is required.")
    rows = []
    # Identical partitions for every view/model; lexical ordering breaks exact ties.
    for view in sorted(inputs):
        for name in sorted(models):
            scores = cross_val_score(clone(models[name]), inputs[view], y, cv=folds,
                                     scoring='balanced_accuracy', error_score='raise', n_jobs=1)
            rows.append(dict(dataset=view, model=name,
                             inner_balanced_accuracy_mean=float(scores.mean()),
                             inner_balanced_accuracy_sd=float(scores.std())))
    scores = pd.DataFrame(rows).sort_values(
        ['inner_balanced_accuracy_mean', 'dataset', 'model'],
        ascending=[False, True, True], kind='stable',
    ).reset_index(drop=True)
    return scores.iloc[0], scores


def _metrics(predictions):
    y = predictions.true_label
    pred = predictions.predicted_label
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(n_subjects=len(y), accuracy=accuracy_score(y, pred),
                balanced_accuracy=balanced_accuracy_score(y, pred),
                sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                roc_auc=roc_auc_score(y, predictions.predicted_probability),
                true_negatives=int(tn), false_positives=int(fp),
                false_negatives=int(fn), true_positives=int(tp))


def evaluate_nested_cv(
    datasets, feature_columns, models, *, n_outer_splits=5, n_inner_splits=3,
    random_state=7, target_col='APOE_group', positive_label='e4_carrier',
    negative_label='non_e4',
):
    """Select inside inner CV, score once per outer-held-out participant.

    Returns summary, per-fold metrics, ID-linked predictions, selections, inner
    scores, and fold assignments. Inner scores are selection diagnostics, not
    independent performance estimates. Pipelines supplied in models must contain
    every learned preprocessing step (e.g. imputation and scaling).
    """
    inputs, y = _aligned_inputs(datasets, feature_columns, target_col,
                                positive_label, negative_label)
    outer_folds = _folds(y, n_outer_splits, random_state)
    # Validate feasibility before starting expensive fits.
    for train, _ in outer_folds:
        _folds(y.iloc[train], n_inner_splits, random_state)
    predictions, selections, scores, assignments, feature_rankings = [], [], [], [], []
    for fold, (train, test) in enumerate(outer_folds, start=1):
        train_y = y.iloc[train]
        inner_folds = _folds(train_y, n_inner_splits, random_state)
        train_inputs = {view: X.iloc[train] for view, X in inputs.items()}
        best, inner_scores = _select_candidate(train_inputs, train_y, models, inner_folds)
        scores.append(inner_scores.assign(outer_fold=fold))
        view, name = best['dataset'], best['model']
        fitted = clone(models[name]).fit(train_inputs[view], train_y)
        selector = getattr(fitted, 'named_steps', {}).get('feature_selection')
        if selector is not None:
            feature_rankings.append(selector.ranking_.assign(
                outer_fold=fold, dataset=view, model=name,
                fitting_subject_ids=json.dumps(selector.fitting_subject_ids_)))
        X_test = inputs[view].iloc[test]
        probabilities = fitted.predict_proba(X_test)[:, list(fitted.classes_).index(1)]
        predictions.append(pd.DataFrame(dict(
            subject_id=y.index[test], outer_fold=fold, dataset=view, model=name,
            true_label=y.iloc[test].to_numpy(), predicted_label=fitted.predict(X_test),
            predicted_probability=probabilities,
        )))
        selections.append(dict(outer_fold=fold, dataset=view, model=name,
                               n_train=len(train), n_test=len(test),
                               selected_inner_balanced_accuracy=best['inner_balanced_accuracy_mean']))
        for inner_fold, (_, val) in enumerate(inner_folds, start=1):
            assignments.extend(dict(outer_fold=fold, subject_id=sid,
                                    role='outer_train', inner_validation_fold=inner_fold)
                               for sid in train_y.index[val])
        assignments.extend(dict(outer_fold=fold, subject_id=sid,
                                role='outer_test', inner_validation_fold=None)
                           for sid in y.index[test])
    predictions = pd.concat(predictions, ignore_index=True).sort_values('subject_id').reset_index(drop=True)
    fold_metrics = pd.DataFrame([
        dict(outer_fold=fold, **_metrics(group))
        for fold, group in predictions.groupby('outer_fold')
    ])
    summary = pd.DataFrame([dict(
        evaluation='exploratory_internal_nested_cv', **_metrics(predictions),
        outer_balanced_accuracy_mean=fold_metrics.balanced_accuracy.mean(),
        outer_balanced_accuracy_sd=fold_metrics.balanced_accuracy.std(ddof=0),
        n_outer_splits=n_outer_splits, n_inner_splits=n_inner_splits,
    )])
    results = dict(summary=summary, fold_metrics=fold_metrics, predictions=predictions,
                selections=pd.DataFrame(selections), inner_scores=pd.concat(scores, ignore_index=True),
                fold_assignments=pd.DataFrame(assignments))
    if feature_rankings:
        results['feature_rankings'] = pd.concat(feature_rankings, ignore_index=True)
    return results


def fit_full_cohort_model(
    datasets, feature_columns, models, *, n_inner_splits=3, random_state=7,
    target_col='APOE_group', positive_label='e4_carrier', negative_label='non_e4',
):
    """Select using full-cohort CV, then refit for future use; no final test score.

    This step must not choose a candidate using outer-fold evaluation scores.
    The returned inner scores are development diagnostics, not final metrics.
    """
    inputs, y = _aligned_inputs(datasets, feature_columns, target_col,
                                positive_label, negative_label)
    best, scores = _select_candidate(inputs, y, models, _folds(y, n_inner_splits, random_state))
    view, name = best['dataset'], best['model']
    fitted = clone(models[name]).fit(inputs[view], y)
    return dict(model=fitted, dataset=view, model_name=name,
                feature_columns=list(inputs[view].columns), fitting_subject_ids=list(y.index),
                target_col=target_col, positive_label=positive_label, negative_label=negative_label,
                selection_scores=scores)
