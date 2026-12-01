import argparse
import json
from pathlib import Path
from signal_analyzer import (
    VARIANT_FREQUENCIES,
    SignalAnalysisResult,
    analyze_signal,
    export_csv,
)
from visualizer import generate_all_figures


def print_report(result: SignalAnalysisResult, variant: int | None) -> None:
    s = result.stats
    header = (
        f"5-AMALIY MASHG'ULOT: SHOVQIN VA TASODIFIY JARAYON TAHLILI"
        if variant is None
        else f"5-AMALIY MASHG'ULOT | VARIANT #{variant} (F = {result.frequency:.0f} Hz)"
    )
    print("=" * 68)
    print(header)
    print("=" * 68)
    print(f"Chastota (F)              : {result.frequency:.2f} Hz")
    print(f"Diskretlash chastotasi    : {result.fs:.0f} Hz (N = {int(s['sample_count'])})")
    print(f"Signal shakli             : {result.waveform}")
    print(f"Shovqin turi              : {result.noise_type} (amplituda = {result.noise_amplitude:.3f})")
    print("-" * 68)
    print(f"Shovqin o'rtacha qiymati  : {s['noise_mean']:.6f}")
    print(f"Shovqin dispersiyasi      : {s['noise_variance']:.6f}")
    print(f"Shovqin standart og'ishi  : {s['noise_std']:.6f}")
    print(f"Shovqinli signal RMS      : {s['signal_rms']:.6f}")
    print(f"Shovqinli signal Std      : {s['noisy_std']:.6f}")
    print(f"Signal-Shovqin Nisbati    : {s['snr_db']:.2f} dB")
    print(f"Spektrdagi asosiy chastota: {s['dominant_freq_hz']:.2f} Hz ({s['peak_spectrum_db']:.2f} dB)")
    print("=" * 68)


def save_summary_json(result: SignalAnalysisResult, json_path: Path, variant: int | None) -> None:
    payload = {
        "variant": variant,
        "frequency_hz": result.frequency,
        "fs_hz": result.fs,
        "waveform": result.waveform,
        "noise_type": result.noise_type,
        "noise_amplitude": result.noise_amplitude,
        "statistics": result.stats,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def run_all_variants(base_dir: Path, noise_amp: float, noise_type: str, seed: int) -> None:
    summary = []
    for var_id, freq in VARIANT_FREQUENCIES.items():
        var_dir = base_dir / f"variant_{var_id:02d}_{int(freq)}Hz"
        res = analyze_signal(
            frequency=freq,
            noise_amplitude=noise_amp,
            noise_type=noise_type,
            seed=seed + var_id,
        )
        generate_all_figures(res, var_dir)
        export_csv(res, str(var_dir / "signal_data.csv"))
        save_summary_json(res, var_dir / "tahlil_natijalari.json", var_id)
        summary.append(
            {
                "variant": var_id,
                "frequency_hz": freq,
                "snr_db": round(res.stats["snr_db"], 3),
                "dominant_freq_hz": round(res.stats["dominant_freq_hz"], 2),
                "noise_std": round(res.stats["noise_std"], 5),
            }
        )
    (base_dir / "barcha_variantlar.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Barcha 20 ta variant natijalari saqlandi: {base_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="5-amaliy mashg'ulot: Shovqin va tasodifiy jarayonlar tahlili"
    )
    parser.add_argument("--variant", type=int, choices=range(1, 21), default=None)
    parser.add_argument("--freq", type=float, default=50.0)
    parser.add_argument("--noise-amp", type=float, default=0.3)
    parser.add_argument(
        "--noise-type",
        choices=["white", "uniform", "pink", "brown", "impulse"],
        default="white",
    )
    parser.add_argument(
        "--waveform",
        choices=["sine", "cosine", "square", "sawtooth", "multitone"],
        default="sine",
    )
    parser.add_argument("--duration", type=float, default=1.0)
    parser.add_argument("--fs", type=float, default=1000.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("natijalar"))
    parser.add_argument("--all-variants", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.all_variants:
        run_all_variants(
            args.output_dir / "variantlar",
            noise_amp=args.noise_amp,
            noise_type=args.noise_type,
            seed=args.seed,
        )
        return

    frequency = VARIANT_FREQUENCIES[args.variant] if args.variant else args.freq
    result = analyze_signal(
        frequency=frequency,
        noise_amplitude=args.noise_amp,
        noise_type=args.noise_type,
        waveform=args.waveform,
        duration=args.duration,
        fs=args.fs,
        seed=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    generate_all_figures(result, args.output_dir)
    export_csv(result, str(args.output_dir / "signal_data.csv"))
    save_summary_json(result, args.output_dir / "tahlil_natijalari.json", args.variant)
    print_report(result, args.variant)
    print(f"Grafiklar va ma'lumotlar saqlandi: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
