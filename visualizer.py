from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from signal_analyzer import SignalAnalysisResult


plt.rcParams.update(
    {
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "-",
        "grid.linewidth": 0.7,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)


def plot_single_series(
    t: np.ndarray,
    y: np.ndarray,
    title: str,
    legend_label: str,
    color: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=160)
    ax.plot(t, y, color=color, linewidth=1.1, label=legend_label)
    ax.set_title(title)
    ax.set_xlabel("Vaqt (s)")
    ax.set_ylabel("Amplituda")
    ax.set_xlim(float(t[0]), float(t[-1]))
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_signal_analyzer_dashboard(
    result: SignalAnalysisResult,
    output_path: Path,
) -> None:
    fig = plt.figure(figsize=(12, 8.5), dpi=160)
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.15], hspace=0.38)

    ax_time = fig.add_subplot(gs[0])
    zoom_end = min(float(result.t[-1]), 0.25)
    mask = result.t <= zoom_end
    ax_time.plot(
        result.t[mask],
        result.noisy_signal[mask],
        color="#7c3aed",
        linewidth=1.15,
        label="Shovqinli signal",
    )
    ax_time.plot(
        result.t[mask],
        result.clean_signal[mask],
        color="#2563eb",
        linewidth=1.0,
        alpha=0.65,
        linestyle="--",
        label=f"Asl signal ({result.frequency:.0f} Hz)",
    )
    ax_time.set_title(
        f"Signal Analyzer: Vaqt sohasi (0 - {zoom_end:.2f} s) | SNR = {result.stats['snr_db']:.2f} dB"
    )
    ax_time.set_xlabel("Vaqt (s)")
    ax_time.set_ylabel("Amplituda")
    ax_time.legend(loc="upper right")

    ax_spec = fig.add_subplot(gs[1])
    ax_spec.plot(
        result.fft_freqs,
        result.noisy_fft_db,
        color="#7c3aed",
        linewidth=1.1,
        label="FFT Quvvat spektri (dB)",
    )
    ax_spec.plot(
        result.psd_freqs,
        result.noisy_psd_db,
        color="#059669",
        linewidth=1.4,
        label="Welch PSD (dB/Hz)",
    )
    ax_spec.axvline(
        result.stats["dominant_freq_hz"],
        color="#ef4444",
        linestyle=":",
        linewidth=1.2,
        label=f"Pik chastota: {result.stats['dominant_freq_hz']:.1f} Hz",
    )
    ax_spec.set_title("Spektral tahlil (Power Spectrum)")
    ax_spec.set_xlabel("Chastota (Hz)")
    ax_spec.set_ylabel("Quvvat (dB)")
    ax_spec.set_xlim(0.0, result.fs / 2.0)
    ax_spec.legend(loc="upper right")

    ax_tf = fig.add_subplot(gs[2])
    pcm = ax_tf.pcolormesh(
        result.spec_times,
        result.spec_freqs,
        result.spec_power_db,
        shading="gouraud",
        cmap="viridis",
    )
    ax_tf.set_title("Vaqt-chastota spektrogrammasi (Time-Frequency)")
    ax_tf.set_xlabel("Vaqt (s)")
    ax_tf.set_ylabel("Chastota (Hz)")
    ax_tf.set_ylim(0.0, min(result.fs / 2.0, max(150.0, result.frequency * 4.0)))
    cbar = fig.colorbar(pcm, ax=ax_tf, pad=0.02)
    cbar.set_label("Quvvat (dB)")

    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_statistical_analysis(
    result: SignalAnalysisResult,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)

    ax_hist = axes[0]
    ax_hist.hist(
        result.noise,
        bins=32,
        density=True,
        alpha=0.7,
        color="#2563eb",
        edgecolor="#ffffff",
        label=f"Shovqin ({result.noise_type})",
    )
    ax_hist.hist(
        result.uniform_noise,
        bins=32,
        density=True,
        alpha=0.4,
        color="#f59e0b",
        edgecolor="#ffffff",
        label="Tekis taqsimot (rand)",
    )
    mu = result.stats["noise_mean"]
    sigma = max(result.stats["noise_std"], 1e-6)
    x_grid = np.linspace(mu - 3.5 * sigma, mu + 3.5 * sigma, 200)
    gaussian_pdf = (1.0 / (sigma * np.sqrt(2.0 * np.pi))) * np.exp(
        -0.5 * ((x_grid - mu) / sigma) ** 2
    )
    ax_hist.plot(x_grid, gaussian_pdf, color="#dc2626", linewidth=1.8, label="Nazariy Gauss")
    ax_hist.set_title("Shovqin gistogrammasi (randn vs rand)")
    ax_hist.set_xlabel("Qiymat")
    ax_hist.set_ylabel("Ehtimollik zichligi")
    ax_hist.legend(loc="upper right", fontsize=8.5)

    ax_corr = axes[1]
    max_lag = min(150, len(result.t) - 1)
    mid = len(result.autocorr_lags) // 2
    sl = slice(mid - max_lag, mid + max_lag + 1)
    ax_corr.plot(
        result.autocorr_lags[sl],
        result.noisy_autocorr[sl],
        color="#7c3aed",
        linewidth=1.1,
        label="Shovqinli signal Rx(tau)",
    )
    ax_corr.plot(
        result.autocorr_lags[sl],
        result.noise_autocorr[sl],
        color="#059669",
        linewidth=1.2,
        alpha=0.85,
        label="Shovqin Rx(tau)",
    )
    ax_corr.set_title("Normallashtirilgan avtokorrelyatsiya funksiyasi")
    ax_corr.set_xlabel("Kechikish (lag)")
    ax_corr.set_ylabel("Rx(tau)")
    ax_corr.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def generate_all_figures(
    result: SignalAnalysisResult,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_single_series(
        result.t,
        result.clean_signal,
        f"Signal (F = {result.frequency:.0f} Hz)",
        "Asl signal",
        "#0072bd",
        output_dir / "01_signal.png",
    )
    plot_single_series(
        result.t,
        result.noise,
        f"Shovqin ({result.noise_type}, sigma={result.noise_amplitude:.2f})",
        "Shovqin",
        "#0072bd",
        output_dir / "02_shovqin.png",
    )
    plot_single_series(
        result.t,
        result.noisy_signal,
        "Shovqinli signal",
        "Shovqinli signal",
        "#0072bd",
        output_dir / "03_shovqinli_signal.png",
    )
    plot_signal_analyzer_dashboard(
        result,
        output_dir / "04_signal_analyzer_spektr.png",
    )
    plot_statistical_analysis(
        result,
        output_dir / "05_statistik_tahlil.png",
    )
