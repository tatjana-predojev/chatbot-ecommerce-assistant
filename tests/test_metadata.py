import io
import json
from pathlib import Path

import polars as pl
import pytest

from pipeline import metadata
from pipeline.stream import MAX_FAILURES, stream_lines


@pytest.mark.parametrize(
    ("value", "price", "status"),
    [
        (24.95, 24.95, "ok"),
        (7, 7.0, "ok"),
        ("24.95", 24.95, "ok"),
        (" $1,234.50 ", 1234.5, "ok"),
        (None, None, "empty"),
        ("", None, "empty"),
        ("None", None, "empty"),
        ("—", None, "empty"),
        (float("nan"), None, "empty"),
        ("$10.99 - $15.99", None, "range"),
        ("10 to 15", None, "range"),
        ("from 12.99", None, "from"),
        ("From $12.99", None, "from"),
        (0, None, "invalid"),
        (-3.0, None, "invalid"),
        ("1,2", None, "invalid"),
        ("see price in cart", None, "invalid"),
        (True, None, "invalid"),
    ],
)
def test_parse_price(value: object, price: float | None, status: str) -> None:
    assert metadata.parse_price(value) == (price, status)


def raw_product(asin: str, price: object = 5.0) -> dict[str, object]:
    return {
        "parent_asin": asin,
        "main_category": None,
        "categories": ["Kitchen"],
        "features": [],
        "description": ["A blue kettle — invented"],
        "details": {"Color": "Blue"},
        "price": price,
        "average_rating": 4.5,
        "rating_number": 10,
        "store": None,
        "images": ["not kept"],
    }


def as_lines(*asins: str) -> bytes:
    return b"".join(json.dumps(raw_product(asin), ensure_ascii=False).encode() + b"\n" for asin in asins)


def test_stream_reads_a_line_again_after_a_cut() -> None:
    data = b"one\ntwo\nthree"  # the last line has no line break
    starts = []

    def open_at(start: int) -> io.BytesIO:
        starts.append(start)
        return io.BytesIO(data[start:6] if len(starts) == 1 else data[start:])

    lines = list(stream_lines(open_at, len(data), wait=lambda _: None))
    assert lines == [(b"one\n", 4), (b"two\n", 8), (b"three", 13)]
    assert starts == [0, 4]


def test_stream_gives_up_when_there_is_no_progress() -> None:
    waits: list[float] = []
    with pytest.raises(ConnectionError, match="gave up at byte 0"):
        list(stream_lines(lambda _: io.BytesIO(b""), 10, wait=waits.append))
    assert len(waits) == MAX_FAILURES


def test_collect_continues_from_the_checkpoint(tmp_path: Path) -> None:
    data = as_lines("a", "skip", "b", "c", "d")
    wanted = {"a", "b", "c", "d"}

    class Crash(io.BytesIO):
        """Stop the program, not only the connection, after three lines."""

        reads = 0

        def readline(self, size: int | None = -1) -> bytes:
            self.reads += 1
            if self.reads > 3:
                raise KeyboardInterrupt
            return super().readline(size)

    # The checkpoint is after two lines, so the third line is written but not covered by it.
    limit = len(as_lines("a", "skip"))
    with pytest.raises(KeyboardInterrupt):
        metadata.collect("X", len(data), wanted, tmp_path, lambda start: Crash(data[start:]), limit)
    assert json.loads((tmp_path / "X.state.json").read_text())["offset"] == limit

    starts = []

    def open_at(start: int) -> io.BytesIO:
        starts.append(start)
        return io.BytesIO(data[start:])

    for _ in range(2):  # the second time, everything is already read
        path = metadata.collect("X", len(data), wanted, tmp_path, open_at, limit)
    assert starts == [limit]
    products = metadata.read_part(path)
    assert products["parent_asin"].to_list() == ["a", "b", "c", "d"]
    assert json.loads(products["details"][0]) == {"Color": "Blue"}
    assert "images" not in products.columns


def test_drop_duplicates_keeps_the_first_row() -> None:
    products = pl.DataFrame({"parent_asin": ["b", "a", "b"], "price": [1.0, 2.0, 3.0]})
    assert metadata.drop_duplicates(products).rows() == [("b", 1.0), ("a", 2.0)]
