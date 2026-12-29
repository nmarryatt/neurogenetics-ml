"""Exploratory one-feature logistic associations with genetic-risk group.

Not disease prediction, mutual EEG-feature adjustment, or validated feature
selection. Both conditions are fitted separately, with one row per participant.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import pointbiserialr
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import PerfectSeparationError, PerfectSeparationWarning

from src.eeg_modelling_constants import ID_COLS
from src.eeg_modelling_data import validate_subject_feature_table

FAMILY_PREFIXES = {
    'paper_informed': ('paper_log_relative_', 'paper_hfd_'),
    'spectral': ('power_', 'theta_beta_ratio_', 'peak_alpha_'),
    'aperiodic_periodic': ('aperiodic_', 'peak_', 'strongest_peak_', 'n_oscillatory_peaks'),
    'time_domain': ('td_', 'hjorth_'),
    'complexity': ('complexity_',),
    'connectivity_graph': ('connectivity_', 'graph_'),
    'microstate': ('microstate_',),
}


def logistic_screen_specs(features):
    """Include all recognised numeric EEG columns, never IDs/genotypes/QC."""
    rows = []
    for column in features.columns:
        if column in ID_COLS or not pd.api.types.is_numeric_dtype(features[column]):
            continue
        family = next((name for name, prefixes in FAMILY_PREFIXES.items()
                       if column.startswith(prefixes)), None)
        if family is None:
            continue
        note = ''
        if family == 'complexity':
            note = 'Old epoch-averaged waveform definition; recompute before ML/biological claims.'
        elif column.startswith('graph_'):
            note = 'Graph threshold/node-count conventions require review; possible QC dependence.'
        elif family == 'microstate':
            note = 'Precomputed templates: exploratory; foldwise fitting needed for primary ML.'
        rows.append(dict(feature=column, family=family,
                         transform='log10' if column.startswith('power_abs_') else 'identity',
                         interpretation_note=note,
                         condition_scope='eyes_closed' if family == 'paper_informed' else 'both'))
    return pd.DataFrame(rows, columns=['feature', 'family', 'transform', 'interpretation_note', 'condition_scope'])


def screen_double_risk_logistic(features, specs=None, *, min_per_group=10):
    """Fit logit(P(double-risk)) = intercept + feature_z + age_z + sex.

    No-risk is the reference; APOE-only is excluded. The feature SD and age SD
    are computed on that model's complete cases. Odds ratios use one transformed
    feature SD. Absolute powers use log10; other existing features retain their
    definitions. No feature imputation, class weighting or p-value screening.

    HC0 sandwich/Wald-normal intervals and p-values are exploratory, not exact
    small-sample inference. BH includes all planned feature-condition tests;
    unestimable tests count as p=1 *only for correction* and stay missing in the
    reported results. Separation, failed convergence and nonfinite estimates are
    reported explicitly, not converted to meaningful-looking p-values.
    """
    validate_subject_feature_table(features)
    if 'risk_group' not in features or not features.risk_group.isin(
            ['no_risk', 'APOE_only', 'double_risk']).all():
        raise ValueError('Validated three-group risk labels are required.')
    if features.groupby('subject_id').risk_group.nunique().gt(1).any():
        raise ValueError('Risk groups disagree across conditions.')
    if not features.sex.dropna().isin([0, 1]).all():
        raise ValueError('Expected sex coding 0/1.')
    specs = logistic_screen_specs(features) if specs is None else specs
    if specs.empty or specs.feature.duplicated().any():
        raise ValueError('Provide a nonempty, unique EEG feature specification.')
    if not specs['transform'].isin(['identity', 'log10']).all():
        raise ValueError('Unsupported feature transform.')
    for name in specs.feature:
        if name in ID_COLS or name not in features or not any(
                name.startswith(prefix) for prefixes in FAMILY_PREFIXES.values() for prefix in prefixes):
            raise ValueError(f'Not an eligible EEG feature: {name}')
    rows = []
    selected = features.loc[features.risk_group.isin(['no_risk', 'double_risk'])]
    for condition, frame in selected.groupby('condition', sort=True):
        for spec in specs.to_dict('records'):
            if spec.get('condition_scope', 'both') not in ['both', condition]:
                continue
            feature = spec['feature']
            raw = pd.to_numeric(frame[feature], errors='raise').replace([np.inf, -np.inf], np.nan)
            invalid_log = int((raw <= 0).sum()) if spec['transform'] == 'log10' else 0
            values = np.log10(raw.where(raw > 0)) if spec['transform'] == 'log10' else raw
            table = pd.DataFrame({'value': values, 'raw': raw, 'age': frame.age, 'sex': frame.sex,
                                  'target': (frame.risk_group == 'double_risk').astype(int)})
            table = table.replace([np.inf, -np.inf], np.nan).dropna()
            y = table.target
            sd = table.value.std(ddof=1)
            record = dict(condition=condition, **spec, n_available=len(frame), n=len(table),
                          n_excluded=len(frame)-len(table), n_nonpositive=invalid_log,
                          n_no_risk=int((y == 0).sum()), n_double_risk=int((y == 1).sum()),
                          status='ok', beta=np.nan, odds_ratio=np.nan, ci_low=np.nan, ci_high=np.nan,
                          p_value=np.nan, point_biserial_r=np.nan,
                          feature_mean=float(table.value.mean()), feature_sd=float(sd),
                          no_risk_raw_mean=float(table.loc[y == 0, 'raw'].mean()),
                          double_risk_raw_mean=float(table.loc[y == 1, 'raw'].mean()),
                          model_warning='')
            if min(record['n_no_risk'], record['n_double_risk']) < min_per_group:
                record['status'] = 'insufficient_group_data'
            elif not np.isfinite(sd) or sd <= 0 or table.value.nunique() < 2:
                record['status'] = 'constant_or_missing_feature'
            elif table.age.std(ddof=1) <= 0:
                record['status'] = 'constant_age_covariate'
            else:
                X = pd.DataFrame({'const': 1., 'feature_z': (table.value-table.value.mean())/sd,
                                  'age_z': (table.age-table.age.mean())/table.age.std(ddof=1),
                                  'sex': table.sex.astype(float)})
                if np.linalg.matrix_rank(X) != X.shape[1]:
                    record['status'] = 'rank_deficient_design'
                else:
                    record['point_biserial_r'] = float(pointbiserialr(y, table.value).statistic)
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter('error', PerfectSeparationWarning)
                            warnings.simplefilter('error', RuntimeWarning)
                            fit = sm.GLM(y, X, family=sm.families.Binomial()).fit(
                                cov_type='HC0', maxiter=200, tol=1e-8)
                            beta = float(fit.params['feature_z'])
                            limits = fit.conf_int().loc['feature_z'].to_numpy()
                            p = float(fit.pvalues['feature_z'])
                            if not fit.converged:
                                record['status'] = 'not_converged'
                            elif not np.isfinite([beta, *limits, p]).all() or (np.abs(limits) > 700).any():
                                record['status'] = 'unstable_inference'
                            else:
                                record.update(beta=beta, odds_ratio=float(np.exp(beta)),
                                              ci_low=float(np.exp(limits[0])), ci_high=float(np.exp(limits[1])),
                                              p_value=p)
                    except (PerfectSeparationError, PerfectSeparationWarning) as exc:
                        record.update(status='separation', model_warning=str(exc))
                    except (np.linalg.LinAlgError, ValueError, RuntimeWarning, OverflowError) as exc:
                        record.update(status='numerical_failure', model_warning=str(exc))
            rows.append(record)
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError('No no-risk/double-risk observations available.')
    planned_p = result.p_value.where(result.status.eq('ok'), 1.).fillna(1.)
    corrected = multipletests(planned_p, method='fdr_bh')[1]
    result['q_fdr'] = np.where(result.status.eq('ok'), corrected, np.nan)
    result['fdr_below_0_05'] = result.q_fdr.lt(.05)
    return result


def plot_logistic_screen(results, *, top_n=15):
    """Display the smallest-q associations per condition, with all tests in BH."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 8), constrained_layout=True)
    for ax, condition in zip(axes, ['eyes_closed', 'eyes_open']):
        shown = results.loc[(results.condition == condition) & results.status.eq('ok')].sort_values(
            ['q_fdr', 'p_value', 'feature']).head(top_n).iloc[::-1]
        if shown.empty:
            ax.set_title(f'{condition}: no estimable models')
            continue
        positions = np.arange(len(shown))
        ax.errorbar(shown.odds_ratio, positions,
                    xerr=np.vstack([shown.odds_ratio-shown.ci_low, shown.ci_high-shown.odds_ratio]),
                    fmt='o', markersize=4, capsize=2)
        ax.axvline(1, color='grey', linestyle='--')
        ax.set_xscale('log')
        ax.set_yticks(positions, shown.feature)
        ax.set_title(condition.replace('_', ' ').title())
        ax.set_xlabel('Adjusted odds ratio per feature SD (pointwise 95% CI)')
    fig.suptitle('Double-risk vs no-risk: smallest-q exploratory associations\nDisplay ranking is not validated feature selection', y=1.04)
    return fig
