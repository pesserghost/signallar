from dataclasses import dataclass
from typing import Dict, Tuple
import csv
import numpy as np
from scipy import signal as sp_signal


VARIANT_FREQUENCIES: Dict[int, float] = {
    1: 10.0, 2: 15.0, 3: 20.0, 4: 25.0, 5: 30.0,
    6: 40.0, 7: 50.0, 8: 10.0, 9: 15.0, 10: 20.0,
    11: 30.0, 12: 40.0, 13: 50.0, 14: 10.0, 15: 15.0,
    16: 20.0, 17: 25.0, 18: 30.0, 19: 40.0, 20: 50.0,
}


@dataclass(frozen=True)
class SignalAnalysisResult:
    t: np.ndarray
    fs: float
    frequency: float
    waveform: str
    noise_type: str
    noise_amplitude: float
    clean_signal: np.ndarray
    noise: np.ndarray
    noisy_signal: np.ndarray
    uniform_noise: np.ndarray
    fft_freqs: np.ndarray
    clean_fft_db: np.ndarray
    noisy_fft_db: np.ndarray
    psd_freqs: np.ndarray
    noisy_psd_db: np.ndarray
    spec_freqs: np.ndarray
    spec_times: np.ndarray
    spec_power_db: np.ndarray
    autocorr_lags: np.ndarray
    noise_autocorr: np.ndarray
    noisy_autocorr: np.ndarray
    stats: Dict[str, float]


def generate_time_axis(duration: float = 1.0, fs: float = 1000.0) -> np.ndarray:
    num_samples = int(round(duration * fs)) + 1
    return np.linspace(0.0, duration, num_samples)


def generate_waveform(
    t: np.ndarray,
    frequency: float,
    amplitude: float = 1.0,
    waveform: str = "sine",
) -> np.ndarray:
    phase = 2.0 * np.pi * frequency * t
    if waveform == "sine":
        return amplitude * np.sin(phase)
    if waveform == "cosine":
        return amplitude * np.cos(phase)
    if waveform == "square":
        return amplitude * sp_signal.square(phase)
    if waveform == "sawtooth":
        return amplitude * sp_signal.sawtooth(phase)
    if waveform == "multitone":
        return amplitude * (
            0.7 * np.sin(phase) + 0.3 * np.sin(2.0 * np.pi * (frequency * 2.5) * t)
        )
    raise ValueError(f"Noma'lum signal turi: {waveform}")


def generate_colored_noise(
    n: int,
    exponent: float,
    rng: np.random.Generator,
) -> np.ndarray:
    white = rng.standard_normal(n)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    scale = np.ones_like(freqs)
    nonzero = freqs > 0
    scale[nonzero] = freqs[nonzero] ** (-exponent / 2.0)
    colored = np.fft.irfft(spectrum * scale, n=n)
    std = np.std(colored)
    return colored / std if std > 0 else colored


def generate_noise(
    n: int,
    noise_type: str = "white",
    amplitude: float = 0.3,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    uniform_raw = rng.random(n) - 0.5
    uniform_norm = uniform_raw / (np.std(uniform_raw) or 1.0)

    if noise_type == "white":
        base = rng.standard_normal(n)
    elif noise_type == "uniform":
        base = uniform_norm
    elif noise_type == "pink":
        base = generate_colored_noise(n, exponent=1.0, rng=rng)
    elif noise_type == "brown":
        base = generate_colored_noise(n, exponent=2.0, rng=rng)
    elif noise_type == "impulse":
        base = 0.15 * rng.standard_normal(n)
        impulse_count = max(3, int(0.025 * n))
        idx = rng.choice(n, size=impulse_count, replace=False)
        signs = rng.choice([-1.0, 1.0], size=impulse_count)
        base[idx] += signs * rng.uniform(2.5, 4.5, size=impulse_count)
    else:
        raise ValueError(f"Noma'lum shovqin turi: {noise_type}")

    return amplitude * base, amplitude * uniform_norm


def compute_spectrum_db(
    x: np.ndarray,
    fs: float,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(x)
    window = np.hanning(n)
    windowed = x * window
    scale = np.sum(window) / 2.0
    fft_vals = np.fft.rfft(windowed)
    mag = np.abs(fft_vals) / (scale if scale > 0 else 1.0)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    power_db = 20.0 * np.log10(np.maximum(mag, 1e-12))
    return freqs, power_db


def compute_welch_psd_db(
    x: np.ndarray,
    fs: float,
) -> Tuple[np.ndarray, np.ndarray]:
    nperseg = min(256, len(x))
    freqs, psd = sp_signal.welch(x, fs=fs, window="hann", nperseg=nperseg)
    psd_db = 10.0 * np.log10(np.maximum(psd, 1e-14))
    return freqs, psd_db


def compute_spectrogram_db(
    x: np.ndarray,
    fs: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    nperseg = min(128, max(32, len(x) // 8))
    noverlap = int(nperseg * 0.75)
    freqs, times, sxx = sp_signal.spectrogram(
        x, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap
    )
    sxx_db = 10.0 * np.log10(np.maximum(sxx, 1e-14))
    return freqs, times, sxx_db


def compute_autocorrelation(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    centered = x - np.mean(x)
    corr = np.correlate(centered, centered, mode="full")
    norm = corr[len(corr) // 2]
    if norm > 0:
        corr = corr / norm
    lags = np.arange(-(len(x) - 1), len(x))
    return lags, corr


def compute_snr_db(clean: np.ndarray, noise: np.ndarray) -> float:
    signal_power = float(np.mean(clean ** 2))
    noise_power = float(np.mean(noise ** 2))
    if noise_power <= 1e-15:
        return float("inf")
    return float(10.0 * np.log10(signal_power / noise_power))


def analyze_signal(
    frequency: float = 50.0,
    noise_amplitude: float = 0.3,
    noise_type: str = "white",
    waveform: str = "sine",
    duration: float = 1.0,
    fs: float = 1000.0,
    seed: int = 42,
) -> SignalAnalysisResult:
    t = generate_time_axis(duration=duration, fs=fs)
    clean = generate_waveform(t, frequency=frequency, amplitude=1.0, waveform=waveform)
    noise, uniform_noise = generate_noise(
        len(t), noise_type=noise_type, amplitude=noise_amplitude, seed=seed
    )
    noisy = clean + noise

    fft_freqs, clean_fft_db = compute_spectrum_db(clean, fs)
    _, noisy_fft_db = compute_spectrum_db(noisy, fs)
    psd_freqs, noisy_psd_db = compute_welch_psd_db(noisy, fs)
    spec_freqs, spec_times, spec_power_db = compute_spectrogram_db(noisy, fs)
    lags, noise_autocorr = compute_autocorrelation(noise)
    _, noisy_autocorr = compute_autocorrelation(noisy)

    dominant_idx = int(np.argmax(noisy_fft_db))
    stats = {
        "signal_mean": float(np.mean(clean)),
        "signal_rms": float(np.sqrt(np.mean(clean ** 2))),
        "noise_mean": float(np.mean(noise)),
        "noise_variance": float(np.var(noise)),
        "noise_std": float(np.std(noise)),
        "noisy_mean": float(np.mean(noisy)),
        "noisy_variance": float(np.var(noisy)),
        "noisy_std": float(np.std(noisy)),
        "noisy_peak_to_peak": float(np.ptp(noisy)),
        "snr_db": compute_snr_db(clean, noise),
        "dominant_freq_hz": float(fft_freqs[dominant_idx]),
        "peak_spectrum_db": float(noisy_fft_db[dominant_idx]),
        "sample_count": float(len(t)),
    }

    return SignalAnalysisResult(
        t=t,
        fs=fs,
        frequency=frequency,
        waveform=waveform,
        noise_type=noise_type,
        noise_amplitude=noise_amplitude,
        clean_signal=clean,
        noise=noise,
        noisy_signal=noisy,
        uniform_noise=uniform_noise,
        fft_freqs=fft_freqs,
        clean_fft_db=clean_fft_db,
        noisy_fft_db=noisy_fft_db,
        psd_freqs=psd_freqs,
        noisy_psd_db=noisy_psd_db,
        spec_freqs=spec_freqs,
        spec_times=spec_times,
        spec_power_db=spec_power_db,
        autocorr_lags=lags,
        noise_autocorr=noise_autocorr,
        noisy_autocorr=noisy_autocorr,
        stats=stats,
    )


def export_csv(result: SignalAnalysisResult, csv_path: str) -> None:
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["vaqt_s", "asl_signal", "shovqin", "shovqinli_signal"])
        for t_val, s_val, n_val, ns_val in zip(
            result.t, result.clean_signal, result.noise, result.noisy_signal
        ):
            writer.writerow([f"{t_val:.6f}", f"{s_val:.8f}", f"{n_val:.8f}", f"{ns_val:.8f}"])
