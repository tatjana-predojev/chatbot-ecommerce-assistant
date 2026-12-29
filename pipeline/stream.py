"""Read the lines of a large remote file without storing it, continuing after a lost connection."""

import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from http.client import HTTPException
from typing import BinaryIO

MAX_FAILURES = 6  # in a row, without reading a single line in between


def open_url(url: str, start: int, size: int) -> BinaryIO:
    """Open `url` at byte `start`. Fail if the server ignores the range or the file has another size."""
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-"})
    response = urllib.request.urlopen(request, timeout=60)
    content_range = response.headers.get("Content-Range", "")
    if response.status != 206 or not re.fullmatch(rf"bytes {start}-\d+/{size}", content_range):
        response.close()
        raise ValueError(f"{url}: expected bytes {start}- of {size}, got {response.status} {content_range!r}")
    return response


def stream_lines(
    open_at: Callable[[int], BinaryIO], size: int, start: int = 0, wait: Callable[[float], None] = time.sleep
) -> Iterator[tuple[bytes, int]]:
    """Yield each line and the offset after it. `start` must be the beginning of a line."""
    offset, failures = start, 0
    while offset < size:
        error: Exception | None = None
        try:
            with open_at(offset) as source:
                while line := source.readline():
                    if not line.endswith(b"\n") and offset + len(line) < size:
                        break  # the connection ended inside a line, so read this line again
                    offset += len(line)
                    failures = 0
                    yield line, offset
        except urllib.error.HTTPError as http_error:
            if http_error.code < 500 and http_error.code != 429:
                raise
            error = http_error
        except (OSError, HTTPException) as connection_error:
            error = connection_error
        if offset < size:
            failures += 1
            if failures > MAX_FAILURES:
                raise ConnectionError(f"gave up at byte {offset:,} of {size:,}") from error
            print(f"connection lost at byte {offset:,} ({error or 'early end'}), trying again")
            wait(2.0**failures)
