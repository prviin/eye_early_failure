import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = (
    "preprocess",
    "prepare",
    "train",
    "evaluate",
    "holdout",
    "table",
    "importance",
    "within-item",
    "fingerprint",
    "durations",
    "plot",
)


def build_commands(args):
    """Run each stage after the files it needs have been created."""
    output = args.output.resolve()
    raw = args.data_root.resolve() if args.data_root else None
    prepared = output / "prepared"
    models = output / "models"
    evaluation = output / "evaluation"
    commands = []
    for stage in STAGES:
        if args.stage not in ("all", stage):
            continue
        if stage == "preprocess":
            command = [
                "src.preprocessing.preprocess",
                "--data-root",
                raw,
                "--output",
                output / "preprocessed",
            ]
        elif stage == "prepare":
            command = [
                "src.preprocessing.prepare",
                "--preprocessed",
                output / "preprocessed",
                "--raw",
                raw,
                "--output",
                prepared,
            ]
        elif stage == "plot":
            command = [
                "src.evaluation.plot",
                "--evaluation",
                evaluation,
                "--output",
                output / "figures/fig2.pdf",
            ]
        else:
            destination = output / stage if stage == "holdout" else evaluation
            if stage == "train":
                destination = models
            command = ["src.run", stage, "--data", prepared, "--output", destination]
            if stage == "train":
                command += ["--jobs", args.jobs]
            if stage in ("evaluate", "table", "importance", "within-item"):
                command += ["--models", models]
            if stage == "table":
                command += ["--holdout", output / "holdout"]
        module, *options = command
        commands.append([sys.executable, "-m", module, *map(str, options)])
    return commands


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i",
        "--data-root",
        type=Path,
        help="PERCEIV data folder with the original directory layout.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=ROOT / "outputs",
        help="Output folder (default: outputs/ beside this script).",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=1,
        help="Parallel training jobs, or -1 for all CPUs (default: 1).",
    )
    parser.add_argument(
        "--stage",
        choices=("all", *STAGES),
        default="all",
        help="Run all stages or one stage (default: all).",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Show commands without running them."
    )
    args = parser.parse_args()
    if args.jobs == 0 or args.jobs < -1:
        parser.error("--jobs must be positive or -1")
    if args.stage in ("all", "preprocess", "prepare"):
        if args.data_root is None:
            parser.error("--data-root is required for preprocessing and preparation")
        if not args.dry_run and not args.data_root.is_dir():
            parser.error(f"Data folder does not exist: {args.data_root}")
    # Stop on failure so later stages never use incomplete outputs.
    for command in build_commands(args):
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            try:
                subprocess.run(command, cwd=ROOT, check=True)
            except subprocess.CalledProcessError as error:
                raise SystemExit(error.returncode) from None


if __name__ == "__main__":
    main()
