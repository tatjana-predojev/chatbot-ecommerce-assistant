import io
import json
from pathlib import Path

import polars as pl
import pytest

from pipeline import reviews

LONG = "This invented kettle boils water quickly and it looks nice."


def raw_review(asin: str = "a", text: str = LONG, **changes: object) -> dict[str, object]:
    row: dict[str, object] = {
        "rating": 5.0,
        "title": "Good",
        "text": text,
        "images": [],
        "asin": "variant",
        "parent_asin": asin,
        "user_id": "SECRET_USER",
        "timestamp": 1_600_000_000_000,
        "helpful_vote": 0,
        "verified_purchase": True,
    }
    return row | changes


def table(*raws: dict[str, object]) -> pl.DataFrame:
    return pl.DataFrame([reviews.parse_review(raw) for raw in raws], schema=reviews.SCHEMA)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("one<br /><br />two", "one two"),
        ("5&#34; wide &amp; blue", '5" wide & blue'),
        ("I <3 it, size < 5 and > 2", "I <3 it, size < 5 and > 2"),
        ("[[VIDEOID:abc123]] See this", "See this"),
        ("My [[ASIN:B000000000 Blue Kettle]] works", "My Blue Kettle works"),
        ("  a \n\t b ", "a b"),
        ("half \ud83d emoji", "half ? emoji"),
    ],
)
def test_clean_text(text: str, expected: str) -> None:
    assert reviews.clean_text(text) == expected


def test_needs_40_characters_after_cleaning() -> None:
    assert reviews.parse_review(raw_review(text="x" * 40)) is not None
    assert reviews.parse_review(raw_review(text="x" * 39 + "<br />")) is None


def test_never_keeps_the_user_id() -> None:
    parsed = reviews.parse_review(raw_review())
    assert "SECRET_USER" not in json.dumps(parsed)
    assert parsed == reviews.parse_review(raw_review(user_id="ANOTHER_USER"))


def test_repeated_texts_are_dropped_per_product() -> None:
    rows = table(
        raw_review("a", helpful_vote=1),
        raw_review("a", LONG.upper(), helpful_vote=3),
        raw_review("b"),
    )
    kept = reviews.drop_repeats(rows)
    assert kept.select("parent_asin", "helpful_vote").rows() == [("a", 3), ("b", 0)]


def test_top_reviews_by_votes_then_newest() -> None:
    raws = [raw_review(text=f"{LONG} {i}", helpful_vote=0, timestamp=1_600_000_000_000 + i) for i in range(25)]
    raws.append(raw_review(text=f"{LONG} old", helpful_vote=2, timestamp=1))
    top = reviews.select_top(table(*raws))
    assert top["timestamp"].to_list() == [1] + [1_600_000_000_000 + i for i in range(24, 5, -1)]
    assert reviews.select_top(table(*reversed(raws))).equals(top)


def test_every_line_belongs_to_one_range() -> None:
    data = b"one\ntwo two\n\nthree\nfour"
    lines = data.splitlines(keepends=True)

    def open_at(start: int) -> io.BytesIO:
        return io.BytesIO(data[start:])

    for step in range(1, len(data) + 2):
        found = []
        for start in range(0, len(data), step):
            found += reviews.range_lines(open_at, len(data), start, min(start + step, len(data)))
        assert found == lines, f"ranges of {step} bytes"


def test_ranges_give_the_same_result_as_one_pass(tmp_path: Path) -> None:
    raws = [
        # The text repeats every 45 reviews, and product "c" is not wanted.
        raw_review("abc"[i % 3], f"{LONG} {i % 45}", helpful_vote=i * 7 % 5, timestamp=10**12 + i, rating=1.0 + i % 5)
        for i in range(200)
    ]
    raws.append(raw_review("a", "short"))
    data = b"".join(json.dumps(raw).encode() + b"\n" for raw in raws)

    def run(name: str, step: int) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, int]]:
        finished = []
        for start in range(0, len(data), step):
            target = tmp_path / f"{name}-{start}"
            end = min(start + step, len(data))
            reviews.process_range(lambda at: io.BytesIO(data[at:]), len(data), start, end, {"a", "b"}, target)
            finished.append(target.with_suffix(".json"))
        return reviews.merge(finished)

    kept, stats, counts = run("one", len(data))
    for step in (3000, 7777):
        other_kept, other_stats, other_counts = run(f"split{step}", step)
        assert other_kept.equals(kept)
        assert other_stats.select("parent_asin", "usable_reviews").equals(stats.select("parent_asin", "usable_reviews"))
        assert other_counts == counts
    reviews.check(kept, stats)
    # 67 + 67 reviews of "a" and "b", plus the short one, but only 15 different texts each.
    assert list(counts.values()) == [201, 135, 134, 30, 30]
    assert "SECRET_USER" not in str(kept.rows())
    assert not any(b"SECRET_USER" in path.read_bytes() for path in tmp_path.iterdir())
