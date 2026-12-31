"""The recorded cost of the paid jobs, which share one budget per provider."""

import json
from pathlib import Path

BUDGET_USD = {"openai": 1.0, "modal": 10.0}
# Files that hold the cost of one job.
SINGLE = ("smoke.json", "latency_l4.json", "latency_openai.json", "training.json")


def spent(folder: Path) -> float:
    """The recorded cost in USD of all jobs, smoke tests, GPU measurements and training runs in a folder."""
    lines = [line for path in folder.rglob("jobs.jsonl") for line in path.read_text().splitlines()]
    single = [path.read_text() for name in SINGLE for path in folder.rglob(name)]
    return sum(json.loads(record)["usd"] for record in (*lines, *single))


def openai_spent(data_dir: Path) -> float:
    return spent(data_dir / "vectors" / "openai_small") + spent(data_dir / "german")


def modal_spent(data_dir: Path, runs_dir: Path) -> float:
    return spent(data_dir / "vectors") - spent(data_dir / "vectors" / "openai_small") + sum(
        spent(runs_dir / name) for name in ("rerankers", "training", "german")
    )


def check_budget(provider: str, already: float, usd: float) -> None:
    """Print the estimate, and stop if it goes over the budget."""
    budget = BUDGET_USD[provider]
    print(f"estimated cost: ${usd:.2f}, already spent on {provider}: ${already:.2f} of ${budget:.2f}")
    if already + usd > budget:
        raise SystemExit("this goes over the budget of the phase")
