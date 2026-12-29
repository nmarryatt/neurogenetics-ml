"""Fixed regional spectra and paired condition changes for exploratory ML.

Extract per participant, with matched good channels across conditions. No group
labels, feature ranking or population-derived cutoffs enter signal extraction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.eeg_modelling_data import validate_subject_feature_table
from src.eeg_paper_analysis import contiguous_four_second_windows, integrate_band

# Delta starts at 1 Hz because the saved signals were high-pass filtered at 1 Hz.
BANDS = {'delta': (1., 4.), 'theta': (4., 7.),
         'alpha1': (7.5, 9.5), 'alpha2': (10., 12.)}
REGION_PREFIXES = {
    'frontal': ('Fp', 'AF', 'AFF', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9', 'F10', 'Fz', 'FFC', 'FFT'),
    'central': ('FC', 'FCC', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'Cz', 'CCP'),
    'temporal': ('FT', 'FTT', 'T7', 'T8', 'TTP', 'TP', 'TPP'),
    'parietal': ('CP', 'CPP', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8', 'P9', 'P10', 'Pz', 'PPO'),
    'occipital': ('PO', 'POO', 'O', 'OI'),
}
FEATURES = [f'regional_log_relative_{band}_{region}' for region in REGION_PREFIXES for band in BANDS]


def extract_paired_regional_spectra(eyes_closed, eyes_open, *, regions=REGION_PREFIXES, min_channels=3):
    """Return two feature/QC rows, matching channel sets within every region.

    Four-second Hamming windows, 50% overlap where original epoch events are
    contiguous. Mean PSD over windows, channel-wise 1–30 Hz normalisation,
    average across regional channels, then natural log. Missing regions produce
    NaN and an explicit count, never another region's value. No interpolation.
    """
    recordings = {name: epochs.copy().pick('eeg', exclude='bads') for name, epochs in
                  [('eyes_closed', eyes_closed), ('eyes_open', eyes_open)]}
    common = sorted(set(recordings['eyes_closed'].ch_names) & set(recordings['eyes_open'].ch_names))
    if not common:
        raise ValueError('No common good EEG channels between conditions.')
    regional_channels = {region: [ch for ch in common if ch.startswith(prefixes)]
                         for region, prefixes in regions.items()}
    assigned = [ch for channels in regional_channels.values() for ch in channels]
    if len(assigned) != len(set(assigned)):
        raise ValueError('Region definitions overlap; assign each electrode once.')
    rows = []
    for condition, epochs in recordings.items():
        eeg = epochs.copy().pick(common)
        data = eeg.get_data()
        if not np.isfinite(data).all():
            raise ValueError('Nonfinite EEG samples.')
        sfreq = float(eeg.info['sfreq'])
        windows = contiguous_four_second_windows(data, eeg.events[:, 0], sfreq)
        freqs, psd = welch(windows, fs=sfreq, window='hamming', nperseg=round(4*sfreq),
                           noverlap=0, detrend='constant', axis=-1)
        mean_psd = psd.mean(axis=0)
        denominator = integrate_band(mean_psd, freqs, 1., 30.)
        if (denominator <= 0).any():
            raise ValueError('Nonpositive power in retained channels.')
        row = dict(condition=condition, n_common_channels=len(common),
                   n_epochs=len(eeg), usable_seconds=len(eeg)*data.shape[-1]/sfreq,
                   n_spectral_windows=len(windows), highpass_hz=float(eeg.info['highpass']), sfreq=sfreq)
        band_ratios = {band: integrate_band(mean_psd, freqs, *limits)/denominator
                       for band, limits in BANDS.items()}
        for region, channels in regional_channels.items():
            row[f'n_channels_{region}'] = len(channels)
            row[f'channels_{region}'] = ','.join(channels)
            picks = [eeg.ch_names.index(ch) for ch in channels]
            for band, relative in band_ratios.items():
                value = float(relative[picks].mean()) if len(picks) >= min_channels else np.nan
                row[f'regional_log_relative_{band}_{region}'] = np.log(value) if value > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def make_spectral_views(features, groups):
    """Subject-ID matched EC and EC + (EO − EC) log-relative-power views.

    Require paired recordings for the same cohort in both views; never silently
    discard a condition. Subtraction on the log scale equals log(EO/EC).
    """
    validate_subject_feature_table(features)
    if groups.subject_id.isna().any() or groups.subject_id.duplicated().any():
        raise ValueError('Group metadata must have unique subject IDs.')
    if not groups.risk_group.isin(['no_risk', 'APOE_only', 'double_risk', 'excluded']).all():
        raise ValueError('Unknown genetic-risk group.')
    if not set(FEATURES).issubset(features):
        raise ValueError('Regional feature schema incomplete.')
    if not features.groupby('subject_id').condition.nunique().eq(2).all():
        raise ValueError('Each participant needs both recording conditions.')
    if not set(features.subject_id).issubset(groups.subject_id):
        raise ValueError('Feature participants lack group metadata.')
    closed = features.loc[features.condition.eq('eyes_closed')].set_index('subject_id')[FEATURES].sort_index()
    opened = features.loc[features.condition.eq('eyes_open')].set_index('subject_id')[FEATURES].reindex(closed.index)
    changes = (opened - closed).add_suffix('_EO_minus_EC')
    metadata = groups.set_index('subject_id')[['risk_group']].reindex(closed.index)
    extreme = metadata.risk_group.isin(['no_risk', 'double_risk'])
    if not extreme.any():
        raise ValueError('No extreme-group participants.')
    ec = metadata.join(closed).loc[extreme].reset_index()
    paired = metadata.join(closed).join(changes).loc[extreme].reset_index()
    return {'regional_EC': ec, 'regional_EC_plus_change': paired}, {
        'regional_EC': FEATURES.copy(), 'regional_EC_plus_change': FEATURES + changes.columns.tolist()}


def make_spectral_models(random_state=7):
    """Small predeclared elastic-net grid, no marginal significance filtering."""
    return {f'elastic_net_C{c}': Pipeline([
        ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(C=c, penalty='elasticnet', l1_ratio=.5, solver='saga',
                                     class_weight='balanced', max_iter=10000,
                                     random_state=random_state)),
    ]) for c in (.01, .1, 1.)}
