"""Exploratory adjusted EEG/genotype associations, separate from ML selection."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


def association_feature_specs():
    """A fixed, interpretable set chosen without looking at genotype p-values."""
    rows = []
    for band in ('delta', 'theta', 'alpha', 'beta', 'gamma_low'):
        rows.extend([
            dict(feature=f'power_abs_{band}_global', family='Absolute power', transform='log10'),
            dict(feature=f'power_rel_{band}_global', family='Relative power', transform='identity'),
        ])
    rows.extend([
        dict(feature='peak_alpha_frequency_posterior', family='Alpha peak', transform='identity'),
        dict(feature='aperiodic_exponent', family='Aperiodic', transform='identity'),
    ])
    rows.extend(dict(feature=f'connectivity_wpli_{band}_mean', family='Connectivity', transform='identity')
                for band in ('theta', 'alpha', 'beta', 'gamma_low'))
    return pd.DataFrame(rows)


def validate_association_data(features):
    required = ['subject_id', 'condition', 'APOE_group', 'PICALM_group', 'age', 'sex']
    if features[required[:2]].isna().any().any() or features.duplicated(required[:2]).any():
        raise ValueError('Require one row per nonmissing subject-condition key.')
    if not features.condition.isin(['eyes_open', 'eyes_closed']).all():
        raise ValueError('Unexpected recording condition.')
    if features.groupby('subject_id')[required[2:]].nunique(dropna=False).gt(1).any().any():
        raise ValueError('Conflicting subject metadata across conditions.')
    for col, allowed in [('APOE_group', ['non_e4', 'e4_carrier']),
                         ('PICALM_group', ['AA_AG', 'GG']), ('sex', [0, 1])]:
        if not features[col].dropna().isin(allowed).all():
            raise ValueError(f'Unrecognised {col} values.')


def analyse_genotype_associations(features, specs=None, *, min_per_group=10):
    """Fit APOE-only and joint main-effect models separately for each condition.

    Outcome = transformed EEG feature; covariates = age and coded sex. Joint
    contrasts are conditional on the other genotype, not causal effects. Missing
    data use per-feature complete cases, with all models for that feature using
    the same participants. No feature screening or ML selection occurs here.
    HC3/t-based intervals are pointwise 95% intervals; BH adjusts the single
    family of all reported genotype coefficient tests across both models,
    features and conditions. Skipped/unestimable tests remain visible.
    """
    validate_association_data(features)
    specs = association_feature_specs() if specs is None else specs
    if specs.feature.duplicated().any() or not specs['transform'].isin(['identity', 'log10']).all():
        raise ValueError('Feature specifications must be unique with supported transformations.')
    rows = []
    for condition, frame in features.groupby('condition', sort=True):
        for spec in specs.to_dict('records'):
            name = spec['feature']
            base = dict(condition=condition, **spec, n_available=len(frame))
            if name not in frame:
                rows.append(dict(**base, model='not_fitted', term='', status='feature_absent'))
                continue
            values = pd.to_numeric(frame[name], errors='raise').replace([np.inf, -np.inf], np.nan)
            nonpositive = int((values <= 0).sum()) if spec['transform'] == 'log10' else 0
            if spec['transform'] == 'log10':
                values = np.log10(values.where(values > 0))
            table = frame[['APOE_group', 'PICALM_group', 'age', 'sex']].copy()
            table['outcome'] = values
            table = table.replace([np.inf, -np.inf], np.nan).dropna()
            table['APOE'] = (table.APOE_group == 'e4_carrier').astype(float)
            table['PICALM_GG'] = (table.PICALM_group == 'GG').astype(float)
            info = dict(**base, n=len(table), n_excluded=len(frame)-len(table),
                        n_nonpositive=nonpositive,
                        n_carrier=int(table.APOE.sum()), n_noncarrier=int((table.APOE == 0).sum()),
                        n_picalm_GG=int(table.PICALM_GG.sum()),
                        n_picalm_AA_AG=int((table.PICALM_GG == 0).sum()))
            sd = table.outcome.std(ddof=1)
            for model, terms in [('APOE_age_sex', ['APOE']),
                                 ('APOE_PICALM_age_sex', ['APOE', 'PICALM_GG'])]:
                status = 'ok'
                if len(table) < 8 or not np.isfinite(sd) or sd <= 0:
                    status = 'insufficient_or_constant_outcome'
                elif min(info['n_carrier'], info['n_noncarrier'],
                         info['n_picalm_GG'], info['n_picalm_AA_AG']) < min_per_group:
                    status = 'insufficient_genotype_group'
                X = sm.add_constant(table[terms + ['age', 'sex']].astype(float), has_constant='add')
                if status == 'ok' and np.linalg.matrix_rank(X.to_numpy()) < X.shape[1]:
                    status = 'rank_deficient_design'
                if status != 'ok':
                    rows.extend(dict(**info, model=model, term=term, status=status) for term in terms)
                    continue
                fit = sm.OLS(table.outcome.astype(float), X).fit(cov_type='HC3', use_t=True)
                influence = fit.get_influence()
                for term in terms:
                    lo, hi = fit.conf_int().loc[term]
                    beta = float(fit.params[term])
                    p = float(fit.pvalues[term])
                    rows.append(dict(**info, model=model, term=term, status='ok' if np.isfinite(p) else 'nonfinite_inference',
                                     beta=beta, ci_low=float(lo), ci_high=float(hi),
                                     beta_sd=beta/sd, ci_low_sd=lo/sd, ci_high_sd=hi/sd,
                                     ratio=10**beta if spec['transform']=='log10' else np.nan,
                                     p_value=p, r_squared=fit.rsquared,
                                     residual_skew=float(pd.Series(fit.resid).skew()),
                                     max_cooks_distance=float(np.max(influence.cooks_distance[0])),
                                     max_leverage=float(np.max(influence.hat_matrix_diag))))
    results = pd.DataFrame(rows)
    results['q_fdr'] = np.nan
    valid = results.status.eq('ok') & results.get('p_value', pd.Series(np.nan, index=results.index)).notna()
    if valid.any():
        results.loc[valid, 'q_fdr'] = multipletests(results.loc[valid, 'p_value'], method='fdr_bh')[1]
    results['fdr_below_0_05'] = results.q_fdr.lt(0.05)
    return results


def plot_joint_associations(results):
    """Show every prespecified joint contrast in outcome-SD units, not just hits."""
    import matplotlib.pyplot as plt
    specs = association_feature_specs()
    conditions = ['eyes_closed', 'eyes_open']
    fig, axes = plt.subplots(1, 2, figsize=(12, 9), sharey=True, constrained_layout=True)
    colors = {'APOE': '#2878a5', 'PICALM_GG': '#ce6a2b'}
    for ax, condition in zip(axes, conditions):
        for offset, (term, color) in zip([-0.12, 0.12], colors.items()):
            for i, feature in enumerate(specs.feature):
                row = results.loc[(results.condition == condition) & (results.feature == feature)
                                  & (results.model == 'APOE_PICALM_age_sex')
                                  & (results.term == term) & results.status.eq('ok')]
                if row.empty:
                    continue
                r = row.iloc[0]
                ax.plot([r.ci_low_sd, r.ci_high_sd], [i+offset]*2, color=color, alpha=.65)
                ax.scatter(r.beta_sd, i+offset, color=color, marker='s' if r.fdr_below_0_05 else 'o', s=30)
        ax.axvline(0, color='grey', linestyle='--')
        ax.set_title(condition.replace('_', ' ').title())
        ax.set_xlabel('Adjusted difference / outcome SD (pointwise 95% CI)')
        ax.set_yticks(range(len(specs)), specs.feature)
    axes[0].invert_yaxis()
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=c, marker='o', label=t) for t,c in colors.items()],
               loc='upper center', ncol=2)
    fig.suptitle('Joint genotype associations: APOE (blue), PICALM GG (orange)\nSquares: BH q < 0.05 across all reported tests', y=1.05)
    return fig
