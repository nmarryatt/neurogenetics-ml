"""Paper-informed EEG outcomes and explicit three-risk-group comparisons.

An approximate reproduction: saved data remain 1-Hz high-pass filtered and use
surviving channels. Four-second windows never bridge rejected epoch gaps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.integrate import trapezoid
from scipy.signal import welch
from statsmodels.stats.multitest import multipletests

BANDS = {'delta': (.5, 4.), 'theta': (4., 7.),
         'alpha1': (7.5, 9.5), 'alpha2': (10., 12.)}
FEATURES = [f'paper_log_relative_{band}' for band in BANDS] + ['paper_hfd_k82']
GROUP_ORDER = ['no_risk', 'APOE_only', 'double_risk']


def make_risk_groups(metadata):
    """Derive groups from validated raw genotypes, not existing model labels.

    PICALM risk is GG (not any-G). Non-e4/e2 participants and the unsupported
    PICALM-only cell are explicitly excluded from this three-group comparison.
    """
    required = ['participant_id', 'APOE_haplotype', 'PICALM_rs3851179', 'age', 'sex']
    table = metadata[required].copy().rename(columns={'participant_id': 'subject_id'})
    if table.subject_id.isna().any() or table.subject_id.duplicated().any():
        raise ValueError('Metadata must have unique, nonmissing participant IDs.')
    table['APOE_haplotype'] = table.APOE_haplotype.astype('string').str.strip()
    table['PICALM_rs3851179'] = table.PICALM_rs3851179.astype('string').str.strip()
    def apoe(value):
        if pd.isna(value):
            raise ValueError('Missing APOE genotype for an analysed participant.')
        alleles = value.split('/')
        if len(alleles) != 2 or not set(alleles) <= {'e2', 'e3', 'e4'}:
            raise ValueError(f'Invalid APOE genotype: {value}')
        return alleles
    alleles = table.APOE_haplotype.map(apoe)
    picalm = table.PICALM_rs3851179.map({'A/A': 0, 'A/G': 0, 'G/A': 0, 'G/G': 1})
    if picalm.isna().any():
        raise ValueError('Missing or invalid PICALM genotype.')
    carrier = alleles.map(lambda a: 'e4' in a)
    table['APOE_group'] = np.where(carrier, 'e4_carrier', 'non_e4')
    table['PICALM_group'] = np.where(picalm == 1, 'GG', 'AA_AG')
    table['risk_group'] = np.select(
        [carrier & (picalm == 1), carrier & (picalm == 0),
         ~carrier & (picalm == 0) & ~alleles.map(lambda a: 'e2' in a)],
        ['double_risk', 'APOE_only', 'no_risk'], default='excluded',
    )
    table['double_risk_target'] = np.where(table.risk_group == 'double_risk', 'double_risk', 'other')
    return table


def contiguous_four_second_windows(data, event_samples, sfreq, *, overlapping=True):
    """Join only adjacent two-second epochs; rejected intervals stay excluded."""
    if data.ndim != 3 or len(data) != len(event_samples):
        raise ValueError('Expected epoch x channel x sample data and one event per epoch.')
    n_samples = data.shape[-1]
    if not np.isclose(n_samples / sfreq, 2.):
        raise ValueError('This reconstruction requires two-second epochs.')
    starts = np.flatnonzero(np.diff(event_samples) == n_samples)
    if not overlapping:
        selected = []
        for start in starts:
            if not selected or start > selected[-1] + 1:
                selected.append(start)
        starts = np.asarray(selected, dtype=int)
    if not len(starts):
        raise ValueError('No contiguous four-second windows remain.')
    return np.concatenate([data[starts], data[starts + 1]], axis=-1)


def integrate_band(psd, freqs, low, high):
    """Piecewise-linear integration with explicit shared band endpoints."""
    if low < freqs[0] or high > freqs[-1] or low >= high:
        raise ValueError('Band endpoints outside the PSD grid.')
    grid = np.r_[low, freqs[(freqs > low) & (freqs < high)], high]
    flat = psd.reshape(-1, psd.shape[-1])
    values = np.stack([np.interp(grid, freqs, row) for row in flat])
    return trapezoid(values, x=grid, axis=-1).reshape(psd.shape[:-1])


def extract_paper_outcomes(epochs):
    """Compute fixed paper-informed outcomes independently for one subject.

    Welch uses real contiguous 4-s Hamming windows with 50% overlap; power is
    averaged across windows before channel-wise normalisation by 1–30 Hz power.
    Relative powers use natural logs, not logits: delta's 0.5–4 Hz numerator
    extends below the 1–30 Hz denominator, so the ratio can legitimately exceed 1.
    HFD uses all good channels, computed on nonoverlapping 4-s windows then
    averaged, never on an epoch-averaged waveform. kmax=82 is fixed from the
    paper, which selected it with this cohort; it is not independently validated.
    """
    import antropy as ant
    eeg = epochs.copy().pick('eeg', exclude='bads')
    data = eeg.get_data()
    if not np.isfinite(data).all() or not len(eeg.ch_names):
        raise ValueError('EEG must contain finite data and retained channels.')
    sfreq = float(eeg.info['sfreq'])
    spectral_windows = contiguous_four_second_windows(data, eeg.events[:, 0], sfreq)
    freqs, psds = welch(spectral_windows, fs=sfreq, window='hamming',
                        nperseg=int(4*sfreq), noverlap=0, detrend='constant', axis=-1)
    mean_psd = psds.mean(axis=0)
    total = integrate_band(mean_psd, freqs, 1., 30.)
    if np.any(total <= 0):
        raise ValueError('Zero-power channel cannot be normalised.')
    result = {}
    for band, limits in BANDS.items():
        relative = float(np.mean(integrate_band(mean_psd, freqs, *limits) / total))
        if not np.isfinite(relative) or relative <= 0:
            raise ValueError(f'{band}: relative power must be finite and positive.')
        result[f'paper_relative_{band}'] = relative
        result[f'paper_log_relative_{band}'] = float(np.log(relative))
    hfd_windows = contiguous_four_second_windows(data, eeg.events[:, 0], sfreq, overlapping=False)
    # No genotype labels, feature selection or parameter tuning enters extraction.
    hfds = [ant.higuchi_fd(np.ascontiguousarray(trace, dtype=float), kmax=82)
            for window in hfd_windows for trace in window]
    result['paper_hfd_k82'] = float(np.mean(hfds))
    result.update(n_channels=len(eeg.ch_names), n_spectral_windows=len(spectral_windows),
                  n_hfd_windows=len(hfd_windows), highpass_hz=float(eeg.info['highpass']),
                  sfreq=sfreq)
    return result


def compare_risk_groups(table, features=FEATURES):
    """HC3 age/sex-adjusted group model; all three explicit pairwise contrasts.

    Five omnibus tests form one BH family. All 15 planned pairwise contrasts
    form a separate BH family. CIs are pointwise 95%, not simultaneous.
    """
    if table.subject_id.duplicated().any() or not table.risk_group.isin(GROUP_ORDER).all():
        raise ValueError('One subject row and supported risk groups required.')
    contrasts = {'APOE_only - no_risk': [0, 1, 0, 0, 0],
                 'double_risk - no_risk': [0, 0, 1, 0, 0],
                 'double_risk - APOE_only': [0, -1, 1, 0, 0]}
    pairs, omnibus = [], []
    for feature in features:
        subset = table[['risk_group', 'age', 'sex', feature]].replace([np.inf, -np.inf], np.nan).dropna()
        counts = subset.risk_group.value_counts().reindex(GROUP_ORDER, fill_value=0)
        if counts.min() < 5 or subset[feature].std() <= 0:
            raise ValueError(f'{feature}: insufficient group data or constant outcome.')
        X = pd.DataFrame({'const': 1., 'APOE_only': (subset.risk_group == 'APOE_only').astype(float),
                          'double_risk': (subset.risk_group == 'double_risk').astype(float),
                          'age': subset.age.astype(float), 'sex': subset.sex.astype(float)})
        if not subset.sex.isin([0, 1]).all() or np.linalg.matrix_rank(X) < X.shape[1]:
            raise ValueError('Invalid sex coding or unidentifiable group/covariate model.')
        fit = sm.OLS(subset[feature], X).fit(cov_type='HC3', use_t=True)
        joint = fit.f_test(np.asarray([[0, 1, 0, 0, 0], [0, 0, 1, 0, 0]]))
        omnibus.append(dict(feature=feature, n=len(subset), n_excluded=len(table)-len(subset),
                            F=float(np.asarray(joint.fvalue).item()), p_value=float(joint.pvalue),
                            max_cooks_distance=float(fit.get_influence().cooks_distance[0].max())))
        for name, vector in contrasts.items():
            test = fit.t_test(vector)
            ci = test.conf_int()[0]
            pairs.append(dict(feature=feature, contrast=name, n=len(subset),
                              beta=float(np.asarray(test.effect).item()), ci_low=ci[0], ci_high=ci[1],
                              p_value=float(np.asarray(test.pvalue).item())))
    omnibus, pairs = pd.DataFrame(omnibus), pd.DataFrame(pairs)
    for result in [omnibus, pairs]:
        result['q_fdr'] = multipletests(result.p_value, method='fdr_bh')[1]
    return omnibus, pairs
