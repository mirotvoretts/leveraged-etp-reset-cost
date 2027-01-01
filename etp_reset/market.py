"""Trigger events of a hypothetical inverse product on public coin prices.

The contract terms follow the oil product in the paper. The index is a spot
pair against USDT on Binance and the prior close is the last price of the
previous UTC day. Run this module to rebuild the event table.
"""

import concurrent.futures
import datetime
import http.client
import json
import pathlib
import re
import threading
import time
from typing import Any, Final, NamedTuple

import pandas as pd

from etp_reset import config
from etp_reset import records

HOST: Final[str] = "data-api.binance.vision"
DAY: Final[int] = 86_400_000
MINUTE: Final[int] = 60_000
WINDOW: Final[int] = 15
FIRST: Final[datetime.date] = datetime.date(2020, 1, 1)
LAST: Final[datetime.date] = datetime.date(2026, 11, 30)
START: Final[float] = 1.2
LEVERAGE: Final[float] = -3.0
MIN_TURNOVER: Final[float] = 10_000_000.0
type Json = Any
WORKERS: Final[int] = 16
PAGE: Final[int] = 1000
LEVERAGED: Final[re.Pattern[str]] = re.compile(r"(UP|DOWN|BULL|BEAR)USDT$")
ORDINARY: Final[frozenset[str]] = frozenset({"JUPUSDT", "SYRUPUSDT"})
RAW_DIR: Final[pathlib.Path] = config.PROJ_ROOT / "data" / "raw"
EVENTS: Final[pathlib.Path] = config.TABLES_DIR / "trigger_events.csv"

_local: threading.local = threading.local()


class Candidate(NamedTuple):
    """A day whose high reached the trigger."""

    symbol: str
    day: int
    close: float
    turnover: float


def fetch(path: str) -> Json:
    """Returns decoded JSON over a connection kept open by each thread."""
    for attempt in range(6):
        link: http.client.HTTPSConnection | None = getattr(_local, "link", None)
        if link is None:
            link = http.client.HTTPSConnection(HOST, timeout=30)
            _local.link = link
        try:
            link.request("GET", path)
            reply: http.client.HTTPResponse = link.getresponse()
            body: bytes = reply.read()
        except (OSError, http.client.HTTPException):
            _local.link = None
            time.sleep(1 + attempt)
            continue
        if reply.status == http.client.OK:
            return json.loads(body)
        if reply.status not in (418, 429):
            raise ConnectionError(f"{reply.status} for {path}")
        time.sleep(float(reply.headers.get("Retry-After", "30")))

    raise ConnectionError(f"No answer for {path}")


def candles(symbol: str, interval: str, begin: int, end: int) -> list[Any]:
    """Returns all candles that open in the half-open time range."""
    rows: list[Any] = []
    while begin < end:
        page: list[Any] = fetch(
            f"/api/v3/klines?symbol={symbol}&interval={interval}"
            f"&startTime={begin}&endTime={end - 1}&limit={PAGE}"
        )
        rows += page
        if len(page) < PAGE:
            break
        begin = page[-1][0] + 1

    return rows


def symbols() -> list[str]:
    """Lists USDT pairs, traded or delisted, without leveraged tokens."""
    listing: Any = fetch("/api/v3/exchangeInfo?permissions=SPOT")
    names: list[str] = [
        entry["symbol"]
        for entry in listing["symbols"]
        if entry["quoteAsset"] == "USDT" and entry["symbol"].isascii()
    ]
    return sorted(
        name for name in names if name in ORDINARY or not LEVERAGED.search(name)
    )


def stamp(date: datetime.date) -> int:
    """Returns the start of a UTC day in milliseconds."""
    moment: datetime.datetime = datetime.datetime(
        date.year, date.month, date.day, tzinfo=datetime.UTC
    )
    return int(moment.timestamp()) * 1000


def candidates(symbol: str) -> list[Candidate]:
    """Finds days that reach the trigger after a day with enough turnover."""
    rows: list[Any] = candles(
        symbol, "1d", stamp(FIRST) - DAY, stamp(LAST) + DAY
    )
    return [
        Candidate(symbol, after[0], float(before[4]), float(before[7]))
        for before, after in zip(rows, rows[1:], strict=False)
        if after[0] - before[0] == DAY
        and float(before[7]) >= MIN_TURNOVER
        and float(after[2]) >= START * float(before[4])
    ]


def first_hit(rows: list[Any], level: float) -> int | None:
    """Returns the opening time of the first candle that reaches a level."""
    return next((row[0] for row in rows if float(row[2]) >= level), None)


def event(candidate: Candidate) -> dict[str, Any] | None:
    """Measures one window from the first second at or above the trigger."""
    level: float = START * candidate.close
    end: int = candidate.day + DAY
    minute: int | None = first_hit(
        candles(candidate.symbol, "1m", candidate.day, end), level
    )
    if minute is None:
        return None
    seconds: list[Any] = candles(
        candidate.symbol, "1s", minute, minute + (WINDOW + 1) * MINUTE + 1000
    )
    opening: int | None = first_hit(seconds, level)
    if opening is None:
        return None

    prices: dict[int, float] = {
        (row[0] - opening) // 1000: float(row[4])
        for row in seconds
        if row[0] >= opening
    }
    if 0 not in prices:
        return None
    path: list[float] = []
    for second in range(60 * WINDOW + 1):
        path.append(prices.get(second, path[-1] if path else prices[0]))

    scale: float = START / path[0]
    return {
        "symbol": candidate.symbol,
        "trigger_utc": datetime.datetime.fromtimestamp(
            opening / 1000, datetime.UTC
        ).strftime("%Y-%m-%d %H:%M:%S"),
        "turnover_usdt": round(candidate.turnover),
        "overshoot": round(path[0] / level, 6),
        "seconds_seen": sum(1 for second in prices if second <= 60 * WINDOW),
        "peak_minutes": round(scale * max(path[::60]), 6),
        "peak_seconds": round(scale * max(path), 6),
        "terminal": round(scale * path[-1], 6),
    }


def empirical_law(terminal: pd.Series) -> records.Law:
    """Returns equal masses on terminal prices scaled to the trigger mean."""
    scaled: pd.Series = terminal * START / terminal.mean()
    counts: pd.Series = scaled.value_counts(normalize=True).sort_index()
    return records.Law(
        tuple(float(price) for price in counts.index),
        tuple(float(mass) for mass in counts),
        START,
        LEVERAGE,
    )


def saved_candidates() -> list[Candidate]:
    """Reads the candidate days or finds and stores them."""
    path: pathlib.Path = RAW_DIR / "candidates.csv"
    if path.exists():
        frame: pd.DataFrame = pd.read_csv(path)
        return [Candidate(*row) for row in frame.itertuples(index=False)]

    names: list[str] = symbols()
    pd.Series(names, name="symbol").to_csv(RAW_DIR / "symbols.csv", index=False)
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        found: list[Candidate] = [
            item for group in pool.map(candidates, names) for item in group
        ]
    pd.DataFrame(found).to_csv(path, index=False)
    return found


def build() -> pd.DataFrame:
    """Writes the event table and resumes after an interruption."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    found: list[Candidate] = saved_candidates()
    path: pathlib.Path = RAW_DIR / "events.jsonl"
    done: dict[str, Any] = {}
    if path.exists():
        for line in path.read_text(encoding="ascii").splitlines():
            done.update(json.loads(line))

    todo: list[Candidate] = [
        item for item in found if f"{item.symbol} {item.day}" not in done
    ]
    with (
        path.open("a", encoding="ascii") as f,
        concurrent.futures.ThreadPoolExecutor(WORKERS) as pool,
    ):
        for item, row in zip(todo, pool.map(event, todo), strict=True):
            record: dict[str, Any] = {f"{item.symbol} {item.day}": row}
            f.write(json.dumps(record) + "\n")
            f.flush()
            done.update(record)

    table: pd.DataFrame = pd.DataFrame([row for row in done.values() if row])
    table = table.sort_values(["trigger_utc", "symbol"], ignore_index=True)
    table.to_csv(EVENTS, index=False)
    return table


if __name__ == "__main__":
    build()
