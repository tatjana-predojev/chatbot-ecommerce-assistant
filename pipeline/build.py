"""Build all data: ESCI, the product details, the query segments, the reviews and the demo catalogue.

Run with `uv run pipeline/build.py`. Steps whose files already exist are skipped, so an interrupted build
continues where it stopped.
"""

import argparse
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

from pipeline import metadata, reviews

FOLDER = Path(__file__).parent


class Step(NamedTuple):
    script: str
    download: int  # bytes
    outputs: tuple[str, ...]  # in the data folder


STEPS = [
    Step("esci.py", 51_286_808 + 1_108_857_465, ("esci/judgments.parquet", "esci/products.parquet")),
    Step("metadata.py", sum(source.size for source in metadata.SOURCES.values()), ("products/metadata.parquet",)),
    Step("segments.py", 1_246_846_569, ("esci/query_segment.parquet",)),
    Step(
        "reviews.py",
        sum(reviews.SIZES.values()),
        ("products/reviews.parquet", "products/review_stats.parquet", "products/review_counts.json"),
    ),
    Step("catalogue.py", 0, ("catalogue/products.parquet", "catalogue/reviews.parquet")),
]


def missing_steps(data_dir: Path, results_dir: Path, steps: Sequence[Step] = STEPS) -> list[Step]:
    """The steps with an output that does not exist. The last step also writes `data.md` to the results."""

    def is_done(step: Step) -> bool:
        paths = [data_dir / output for output in step.outputs]
        if step.script == "catalogue.py":
            paths.append(results_dir / "data.md")
        return all(path.exists() for path in paths)

    return [step for step in steps if not is_done(step)]


def run_script(step: Step, data_dir: Path, results_dir: Path) -> None:
    command = [sys.executable, str(FOLDER / step.script), "--data-dir", str(data_dir)]
    if step.script == "catalogue.py":
        command += ["--results-dir", str(results_dir)]
    subprocess.run(command, check=True)


def build(data_dir: Path, results_dir: Path, run: Callable[[Step, Path, Path], None] = run_script) -> None:
    """Run the missing steps in order. An error stops the build."""
    todo = missing_steps(data_dir, results_dir)
    for step in STEPS:
        print(f"{step.script:13} {f'{step.download / 1e9:.1f} GB' if step in todo else 'already done'}")
    total = sum(step.download for step in todo)
    print(f"to download: {total / 1e9:.1f} GB, or less if an earlier build was interrupted", flush=True)
    for number, step in enumerate(todo, start=1):
        print(f"\n[{number}/{len(todo)}] {step.script}", flush=True)
        run(step, data_dir, results_dir)
    print("\nall data is built")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    try:
        build(args.data_dir, args.results_dir)
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"{Path(error.cmd[1]).name} failed, see above. Run this again to continue.") from None


if __name__ == "__main__":
    main()
