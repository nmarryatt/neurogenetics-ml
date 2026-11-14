from __future__ import annotations

from importlib import util

import mne
import numpy as np
from scipy.integrate import simpson
from scipy.stats import kurtosis, skew

import src.eeg_feature_config as cfg
from src.eeg_feature_tables import available_channels


def bandpower_from_psd(
    psd: np.ndarray,
    freqs: np.ndarray,
    fmin: float,
    fmax: float,
) -> np.ndarray:
    """Integrate PSD values over a frequency band."""
    mask = (freqs >= fmin) & (freqs < fmax)
    if not np.any(mask):
        return np.full(psd.shape[:-1], np.nan)
    return simpson(psd[..., mask], x=freqs[mask], axis=-1)


def compute_spectral_features(epochs: mne.Epochs) -> dict[str, float]:
    """Compute global and regional bandpower features from cleaned epochs."""
    n_per_seg = int(round(epochs.info["sfreq"] * cfg.WELCH_WINDOW_S))
    spectrum = epochs.compute_psd(
        method="welch",
        fmin=cfg.PSD_FMIN,
        fmax=cfg.PSD_FMAX,
        picks="eeg",
        exclude="bads",
        n_per_seg=n_per_seg,
        n_fft=n_per_seg,
    )
    psd = spectrum.get_data()
    freqs = spectrum.freqs
    ch_names = spectrum.ch_names
    total_power = bandpower_from_psd(psd, freqs, cfg.PSD_FMIN, cfg.PSD_FMAX)

    features = {}
    for band_name, (fmin, fmax) in cfg.EEG_BANDS.items():
        bp = bandpower_from_psd(psd, freqs, fmin, fmax)
        features[f"power_abs_{band_name}_global"] = float(np.nanmean(bp))
        features[f"power_rel_{band_name}_global"] = float(np.nanmean(bp / total_power))

        for region_name, region_channels in cfg.REGIONS.items():
            picks = [
                ch_names.index(ch)
                for ch in available_channels(epochs, region_channels)
                if ch in ch_names
            ]
            if picks:
                features[f"power_abs_{band_name}_{region_name}"] = float(
                    np.nanmean(bp[:, picks])
                )
                features[f"power_rel_{band_name}_{region_name}"] = float(
                    np.nanmean((bp / total_power)[:, picks])
                )

    posterior_channels = available_channels(
        epochs,
        cfg.REGIONS["parietal"] + cfg.REGIONS["occipital"],
    )
    posterior_picks = [ch_names.index(ch) for ch in posterior_channels if ch in ch_names]
    alpha_mask = (freqs >= cfg.EEG_BANDS["alpha"][0]) & (freqs < cfg.EEG_BANDS["alpha"][1])
    if posterior_picks and np.any(alpha_mask):
        posterior_alpha = psd[:, posterior_picks][:, :, alpha_mask].mean(axis=(0, 1))
        features["peak_alpha_frequency_posterior"] = float(
            freqs[alpha_mask][np.argmax(posterior_alpha)]
        )

    if all(
        key in features
        for key in ["power_abs_theta_global", "power_abs_beta_global"]
    ):
        features["theta_beta_ratio_global"] = (
            features["power_abs_theta_global"] / features["power_abs_beta_global"]
        )

    return features


def compute_time_domain_features(epochs: mne.Epochs) -> dict[str, float]:
    """Compute simple waveform and Hjorth features."""
    data = epochs.copy().pick("eeg", exclude="bads").get_data() * 1e6
    diff = np.diff(data, axis=-1)
    variance = np.var(data, axis=-1)
    diff_variance = np.var(diff, axis=-1)
    mobility = np.sqrt(diff_variance / variance)
    complexity = np.sqrt(np.var(np.diff(diff, axis=-1), axis=-1) / diff_variance)
    complexity = complexity / mobility

    return {
        "td_mean_uv": float(np.mean(data)),
        "td_sd_uv": float(np.std(data)),
        "td_peak_to_peak_uv": float(np.mean(np.ptp(data, axis=-1))),
        "td_line_length_uv": float(np.mean(np.sum(np.abs(diff), axis=-1))),
        "td_skew": float(skew(data.reshape(-1), nan_policy="omit")),
        "td_kurtosis": float(kurtosis(data.reshape(-1), nan_policy="omit")),
        "hjorth_activity": float(np.nanmean(variance)),
        "hjorth_mobility": float(np.nanmean(mobility)),
        "hjorth_complexity": float(np.nanmean(complexity)),
    }


def compute_aperiodic_features(epochs: mne.Epochs) -> dict[str, float]:
    """Compute aperiodic and oscillatory peak features with specparam."""
    if util.find_spec("specparam") is None:
        return {}

    from specparam import SpectralModel

    n_per_seg = int(round(epochs.info["sfreq"] * cfg.WELCH_WINDOW_S))
    spectrum = epochs.compute_psd(
        method="welch",
        fmin=cfg.PSD_FMIN,
        fmax=cfg.PSD_FMAX,
        picks="eeg",
        exclude="bads",
        n_per_seg=n_per_seg,
        n_fft=n_per_seg,
    )
    freqs = spectrum.freqs
    mean_psd = spectrum.get_data().mean(axis=(0, 1))

    model = SpectralModel(peak_width_limits=(1.0, 8.0), max_n_peaks=6, verbose=False)
    model.fit(freqs, mean_psd, [cfg.PSD_FMIN, cfg.PSD_FMAX])

    if hasattr(model, "aperiodic_params_"):
        aperiodic_params = np.asarray(model.aperiodic_params_)
        peak_params = np.asarray(model.peak_params_)
    else:
        param_dict = model.results.params.asdict()
        aperiodic_params = np.asarray(
            param_dict.get("aperiodic_fit", model.get_params("aperiodic"))
        )
        peak_params = np.asarray(param_dict.get("peak_fit", np.empty((0, 3))))
        if peak_params.ndim == 0:
            peak_params = np.empty((0, 3))

    features = {
        "aperiodic_offset": float(aperiodic_params[0]),
        "aperiodic_exponent": float(aperiodic_params[1]),
        "n_oscillatory_peaks": int(len(peak_params)),
    }
    if len(peak_params) > 0:
        strongest_peak = peak_params[np.argmax(peak_params[:, 1])]
        features.update(
            {
                "strongest_peak_frequency": float(strongest_peak[0]),
                "strongest_peak_power": float(strongest_peak[1]),
                "strongest_peak_bandwidth": float(strongest_peak[2]),
            }
        )
    return features


