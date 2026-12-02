"""
Запускает ансамбль моделей UVR5 (через audio-separator) для качественного
разделения голоса и музыки/фона.

Используется как:
  python uvr5_run.py --input <path> --output-dir <dir> --model-dir <dir>
                     --models <m1> [<m2> ...] [--algorithm avg_fft]
"""

import argparse
import logging
import os
import sys
from pathlib import Path


def _prepend_portable_ffmpeg():
    app_dir = Path(__file__).parent.resolve()
    ff_dir = app_dir / "ffmpeg"
    if ff_dir.is_dir():
        os.environ["PATH"] = str(ff_dir) + os.pathsep + os.environ.get("PATH", "")


def main():
    parser = argparse.ArgumentParser(description="TranscribeStudio UVR5 Ensemble Runner")
    parser.add_argument("--input", required=True, help="Path to input audio file")
    parser.add_argument("--output-dir", required=True, help="Output directory for separated stems")
    parser.add_argument("--model-dir", required=True, help="Directory for cached UVR5 models")
    parser.add_argument("--models", nargs="+", required=True, help="List of UVR5 model filenames for ensemble")
    parser.add_argument("--algorithm", default="avg_fft", help="Ensemble algorithm (avg_fft, min_fft, max_fft, avg_wave)")
    parser.add_argument("--vocals-name", default="vocals", help="Output filename stem for Vocals")
    parser.add_argument("--inst-name", default="no_vocals", help="Output filename stem for Instrumental")
    args = parser.parse_args()

    _prepend_portable_ffmpeg()

    # Configure logging cleanly to stdout so parent process reads progress immediately
    log_fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    from audio_separator.separator import Separator

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)

    print(
        f"[UVR5] Инициализация ансамбля ({len(args.models)} модели, алгоритм={args.algorithm}): {', '.join(args.models)}",
        flush=True,
    )

    separator = Separator(
        log_level=logging.INFO,
        log_formatter=log_fmt,
        model_file_dir=args.model_dir,
        output_dir=args.output_dir,
        output_format="WAV",
        normalization_threshold=0.9,
        amplification_threshold=0.0,
        output_single_stem=None,  # Needed so ensemble maps both 'vocals' and 'other'/'Instrumental' reliably
        sample_rate=44100,
        ensemble_algorithm=args.algorithm if len(args.models) > 1 else None,
    )

    separator.load_model(args.models if len(args.models) > 1 else args.models[0])

    custom_names = {
        "Vocals": args.vocals_name,
        "Instrumental": args.inst_name,
    }
    output_files = separator.separate(args.input, custom_names)
    print(f"[UVR5] Файлы созданы: {output_files}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
