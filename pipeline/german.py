"""Translate home and kitchen queries into German, and back to English, with `gpt-6-luna`.

Run with `uv run pipeline/german.py`. Without `--yes` it only shows what is missing and what it would cost.
Every answer is kept in `data/german/jobs.jsonl`, so no query is translated twice, and an interrupted job continues.
The result is `data/german/queries.parquet` and, without any query text, `results/german_queries.json`.
Nobody corrects a translation by hand. `--sample 10` translates only 10 dev queries and shows them.
"""

import argparse
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import polars as pl

from eval.metrics import SEED
from pipeline import costs

MODEL = "gpt-6-luna"
USD_PER_TOKEN = {"input": 0.10 / 1e6, "output": 0.50 / 1e6}
QUERIES_PER_SPLIT = 300
SEGMENT = "home_kitchen"
ATTEMPTS = 2
THREADS = 8
# Task -> reasoning effort and instructions. A chat would translate back during a search, so that has to be fast.
TASKS = {
    "german": (
        "low",
        (
            "Translate this search query from an online shop into German, the way a German shopper would type it into the "
            "search box: short, not a full sentence. Keep brand names, model numbers, sizes and all other numbers "
            "unchanged, and write numbers as digits where the query has digits. Do not convert units. Do not add or "
            "explain anything. Answer only with the German query."
        ),
    ),
    "english": (
        "none",
        (
            "Translate this German search query from an online shop into English, the way an American shopper would type it "
            "into the search box. Keep brand names, model numbers, sizes and all other numbers unchanged. Do not add or "
            "explain anything. Answer only with the English query."
        ),
    ),
}
# A high guess for the estimate: tokens per call, with the reasoning.
TOKENS_PER_CALL = {"german": (150, 150), "english": (150, 20)}

# Takes a task and a text. Returns the answer and the numbers of input and output tokens.
Ask = Callable[[str, str], tuple[str, int, int]]


def choose_queries(judgments: pl.DataFrame, segments: pl.DataFrame, per_split: int = QUERIES_PER_SPLIT) -> pl.DataFrame:
    """Up to `per_split` random dev and test queries of the segment, without those that have non-English letters."""
    other_letters = r"[\p{L}--[a-zA-Z]]"
    queries = (
        judgments.filter(pl.col("split").is_in(["dev", "test"]))
        .select("query_id", "split", "query")
        .unique()
        .join(segments.filter(pl.col("segment") == SEGMENT), on="query_id", how="semi")
        .filter(~pl.col("query").str.contains(other_letters))
        .sort("query_id")
    )
    parts = [queries.filter(pl.col("split") == split) for split in ("dev", "test")]
    return pl.concat([part.sample(min(per_split, part.height), seed=SEED, shuffle=True) for part in parts])


def numbers(text: str) -> Counter[str]:
    """The numbers in a text. A decimal comma counts as a decimal point."""
    return Counter(number.replace(",", ".") for number in re.findall(r"\d+(?:[.,]\d+)?", text))


def problem(query: str, answer: str) -> str | None:
    """Why a translation is not accepted, or None."""
    if not answer.strip():
        return "empty"
    if numbers(query) - numbers(answer):
        return "number missing"
    if "\n" in answer.strip() or len(answer) > 3 * len(query) + 20:
        return "too long"
    return None


def read_answers(folder: Path) -> list[dict]:
    path = folder / "jobs.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def accepted(answers: Iterable[dict], task: str) -> dict[int, str]:
    return {row["query_id"]: row["answer"] for row in answers if row["task"] == task and row["problem"] is None}


def open_queries(texts: dict[int, str], answers: list[dict], task: str) -> dict[int, str]:
    """The texts without an accepted answer that were asked less than twice."""
    done = accepted(answers, task)
    asked = Counter(row["query_id"] for row in answers if row["task"] == task)
    return {key: value for key, value in texts.items() if key not in done and asked[key] < ATTEMPTS}


def translate(texts: dict[int, str], task: str, folder: Path, ask: Ask) -> dict[int, str]:
    """Ask for all missing translations, save every answer at once, and return the accepted ones."""
    folder.mkdir(parents=True, exist_ok=True)
    while todo := open_queries(texts, read_answers(folder), task):
        with ThreadPoolExecutor(THREADS) as pool, (folder / "jobs.jsonl").open("a") as file:
            results = pool.map(lambda item: (*item, *ask(task, item[1])), todo.items())
            for query_id, text, answer, tokens_in, tokens_out in results:
                # A number lost on the way back is a real weakness of that method, so it is not a reason to ask again.
                why = problem(text, answer) if task == "german" else (None if answer.strip() else "empty")
                record = {
                    "query_id": query_id,
                    "task": task,
                    "answer": answer.strip(),
                    "problem": why,
                    "tokens": [tokens_in, tokens_out],
                    "usd": tokens_in * USD_PER_TOKEN["input"] + tokens_out * USD_PER_TOKEN["output"],
                    "date": datetime.now(UTC).isoformat(timespec="seconds"),
                }
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
                file.flush()
    return accepted(read_answers(folder), task)


def openai_ask() -> Ask:
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    client = OpenAI(max_retries=10)

    def ask(task: str, text: str) -> tuple[str, int, int]:
        effort, instructions = TASKS[task]
        response = client.responses.create(
            model=MODEL,
            instructions=instructions,
            input=text,
            reasoning={"effort": effort},
            max_output_tokens=2_000,
            store=False,
        )
        return response.output_text, response.usage.input_tokens, response.usage.output_tokens

    return ask


def estimate_usd(calls: dict[str, int]) -> float:
    return sum(
        count * (TOKENS_PER_CALL[task][0] * USD_PER_TOKEN["input"] + TOKENS_PER_CALL[task][1] * USD_PER_TOKEN["output"])
        for task, count in calls.items()
    )


def add_translations(queries: pl.DataFrame, answers: list[dict]) -> pl.DataFrame:
    """The queries that have both translations, as the columns `german` and `back`."""
    table = queries
    for task, column in (("german", "german"), ("english", "back")):
        rows = list(accepted(answers, task).items())
        table = table.join(
            pl.DataFrame(rows, schema={"query_id": pl.Int64, column: pl.String}, orient="row"), on="query_id"
        )
    return table.sort("query_id")


def check_summary(queries: pl.DataFrame, answers: list[dict]) -> dict[str, object]:
    """The results of the automatic check, per split. Numbers only."""
    german = accepted(answers, "german")
    back = accepted(answers, "english")
    result: dict[str, object] = {}
    for (split,), part in queries.group_by("split", maintain_order=True):
        texts = dict(part.select("query_id", "query").iter_rows())
        failed = [row for row in answers if row["task"] == "german" and row["query_id"] in texts and row["problem"]]
        kept = {key: german[key] for key in texts if key in german}
        result[split] = {
            "queries": len(texts),
            "failed_first": len({row["query_id"] for row in failed}),
            "reasons": dict(Counter(row["problem"] for row in failed)),
            "dropped": len(texts) - len(kept),
            "kept": len(kept),
            "identical_to_english": sum(value.lower() == texts[key].lower() for key, value in kept.items()),
            "back_identical_to_english": sum(back.get(key, "").lower() == texts[key].lower() for key in kept),
            "back_number_missing": sum(bool(numbers(texts[key]) - numbers(back.get(key, ""))) for key in kept),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yes", action="store_true", help="start the paid job")
    parser.add_argument("--sample", type=int, help="translate only this many dev queries and show them")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    folder: Path = args.data_dir / "german"

    judgments = pl.read_parquet(args.data_dir / "esci" / "judgments.parquet")
    queries = choose_queries(judgments, pl.read_parquet(args.data_dir / "esci" / "query_segment.parquet"))
    if args.sample:
        queries = queries.filter(pl.col("split") == "dev").head(args.sample)
    texts = dict(queries.select("query_id", "query").iter_rows())
    answers = read_answers(folder)
    done = accepted(answers, "english")
    calls = {"german": len(open_queries(texts, answers, "german")), "english": sum(key not in done for key in texts)}
    print(f"{queries.height} queries, missing: {calls['german']} into German, {calls['english']} back to English")
    if any(calls.values()):
        costs.check_budget("openai", costs.openai_spent(args.data_dir), estimate_usd(calls))
        if not args.yes:
            print("add --yes to start")
            return
        ask = openai_ask()
        german = translate(texts, "german", folder, ask)
        translate({key: german[key] for key in texts if key in german}, "english", folder, ask)
        answers = read_answers(folder)

    print(f"spent on translations: ${sum(row['usd'] for row in answers):.4f}")
    table = add_translations(queries, answers)
    if args.sample:
        for row in table.iter_rows(named=True):
            print(f"{row['query']}  |  {row['german']}  |  {row['back']}")
        return
    table.write_parquet(folder / "queries.parquet")
    summary = {
        "model": MODEL,
        "reasoning_effort": {task: effort for task, (effort, _) in TASKS.items()},
        "checks": check_summary(queries, answers),
        "usd": round(sum(row["usd"] for row in answers), 4),
        "versions": {"openai": version("openai")},
        "date": max(row["date"] for row in answers),
    }
    path: Path = args.results_dir / "german_queries.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
