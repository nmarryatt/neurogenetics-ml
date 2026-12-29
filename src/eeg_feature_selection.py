"""Training-fold logistic ranking for exploratory genetic-group prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.eeg_logistic_screen import logistic_screen_specs
from src.eeg_modelling_data import validate_subject_feature_table


def prepare_extreme_group_inputs(screen_data):
    """Eyes-closed, no-risk/double-risk only; exclusions fixed by definitions.

    No association table or full-cohort p-values enter this function. Absolute
    power is log10 transformed; invalid values become missing for fold imputation.
    """
    validate_subject_feature_table(screen_data)
    if not screen_data.risk_group.isin(['no_risk', 'APOE_only', 'double_risk']).all():
        raise ValueError('Expected validated genetic-risk labels.')
    if screen_data.groupby('subject_id').risk_group.nunique().gt(1).any():
        raise ValueError('Risk groups disagree across conditions.')
    specs = logistic_screen_specs(screen_data)
    specs['included'] = ~specs.family.isin(['microstate', 'complexity', 'connectivity_graph'])
    specs['exclusion_reason'] = np.where(
        specs.included, '', 'Deferred: template leakage or connectivity/complexity definition review.')
    selected = specs.loc[specs.included]
    frame = screen_data.loc[
        screen_data.condition.eq('eyes_closed') & screen_data.risk_group.isin(['no_risk', 'double_risk']),
        ['subject_id', 'risk_group', *selected.feature],
    ].copy()
    for spec in selected.itertuples():
        values = frame[spec.feature].replace([np.inf, -np.inf], np.nan)
        frame[spec.feature] = np.log10(values.where(values > 0)) if spec.transform == 'log10' else values
    return {'eyes_closed': frame}, {'eyes_closed': selected.feature.tolist()}, specs


class LogisticFeatureSelector(TransformerMixin, BaseEstimator):
    """Rank absolute one-feature regularised logistic coefficients per train fold.

    This predictive rank is unadjusted for age/sex and has no inferential p-value.
    Features are median-imputed and standardised using this fit's subjects only.
    Constants/all-missing fields are ineligible. Ties break by feature name.
    transform returns original selected columns; downstream model preprocessing
    is fitted separately within the same training partition.
    """

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame) or X.columns.duplicated().any() or X.index.has_duplicates:
            raise ValueError('Need a numeric DataFrame with unique columns and subject index.')
        if not all(pd.api.types.is_numeric_dtype(X[c]) for c in X):
            raise ValueError('Predictors must be numeric.')
        if self.k != 'all' and (not isinstance(self.k, int) or isinstance(self.k, bool) or self.k < 1):
            raise ValueError("k must be a positive integer or 'all'.")
        labels = np.asarray(y)
        if len(labels) != len(X) or set(labels) != {0, 1}:
            raise ValueError('Both binary classes and matching rows are required.')
        if isinstance(y, pd.Series) and not y.index.equals(X.index):
            raise ValueError('Feature and label subject order must agree.')
        if np.isinf(X.to_numpy(dtype=float)).any():
            raise ValueError('Replace invalid values before fitting.')
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.fitting_subject_ids_ = X.index.tolist()
        eligible = X.columns[X.nunique(dropna=True).gt(1)]
        if len(eligible) == 0:
            raise ValueError('No varying features in this training partition.')
        values = StandardScaler().fit_transform(SimpleImputer(strategy='median').fit_transform(X[eligible]))
        coefficients = []
        for j in range(len(eligible)):
            model = LogisticRegression(C=1., class_weight='balanced', solver='lbfgs', max_iter=2000)
            model.fit(values[:, [j]], labels)
            coefficients.append(float(model.coef_[0, 0]))
        self.ranking_ = pd.DataFrame({'feature': eligible, 'coefficient': coefficients})
        self.ranking_['score'] = self.ranking_.coefficient.abs()
        self.ranking_ = self.ranking_.sort_values(['score', 'feature'], ascending=[False, True]).reset_index(drop=True)
        count = len(eligible) if self.k == 'all' else min(self.k, len(eligible))
        self.selected_features_ = self.ranking_.feature.head(count).tolist()
        self.ranking_['selected'] = self.ranking_.feature.isin(self.selected_features_)
        return self

    def transform(self, X):
        check_is_fitted(self, 'selected_features_')
        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError('Predictor schema/order differs from fitting data.')
        return X.loc[:, self.selected_features_].copy()

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'selected_features_')
        return np.asarray(self.selected_features_, dtype=object)


def make_reduced_feature_models(models, sizes=(5, 10, 'all')):
    """Freeze a small candidate grid; inner CV chooses count and algorithm."""
    return {
        f'{name}__features_{k}': Pipeline([
            ('feature_selection', LogisticFeatureSelector(k=k)), *clone(model).steps,
        ])
        for name, model in models.items() for k in sizes
    }
