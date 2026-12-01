"""Train number <-> name reference, from the public datameet/railways dataset (CC0 licence).

    python -m pipeline.trains            # trains.json -> data/trains.csv (~5,000 trains), stations.json -> data/stations.csv

The dataset is from ~2016, so trains introduced since then (e.g. 19316, 20912) are missing.
Those are NOT guessed: they are returned as "unmatched" and listed in data/rpf_unmatched_trains.csv
for a human to resolve.
"""

from __future__ import annotations

import csv
import difflib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

SOURCE = "https://raw.githubusercontent.com/datameet/railways/master/trains.json"
FIELDS = ["number", "name", "type", "from_station", "to_station"]


def download(dest: Path) -> int:
    r = httpx.get(SOURCE, timeout=120, follow_redirects=True)
    r.raise_for_status()
    rows = []
    for f in r.json()["features"]:
        p = f["properties"]
        rows.append({"number": p["number"], "name": p["name"].strip(), "type": p.get("type", ""),
                     "from_station": p.get("from_station_name", ""), "to_station": p.get("to_station_name", "")})
    rows.sort(key=lambda x: x["number"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


STATIONS_SOURCE = "https://raw.githubusercontent.com/datameet/railways/master/stations.json"


def download_stations(dest: Path) -> int:
    """data/stations.csv (code, name, state, zone): the reference list khoya.stations matches against."""
    r = httpx.get(STATIONS_SOURCE, timeout=120, follow_redirects=True)
    r.raise_for_status()
    rows = [{"code": p["code"], "name": p["name"].strip(), "state": p.get("state") or "", "zone": p.get("zone") or ""}
            for f in r.json()["features"] if (p := f["properties"]).get("state") and p.get("name")]  # drops XX- placeholders
    rows.sort(key=lambda x: x["code"])
    with open(dest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["code", "name", "state", "zone"])
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def _norm(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    s = re.sub(r"\b(express|exp|superfast|sf|special|spl|mail|passenger|local)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class TrainMatch:
    number: str      # "" if unmatched
    name: str
    how: str         # "number" | "name" | "unmatched"
    score: float = 1.0


class TrainTable:
    def __init__(self, rows: list[dict]):
        self.by_number = {r["number"].zfill(5): r for r in rows}
        self._names = [(_norm(r["name"]), r["number"].zfill(5)) for r in rows]

    @classmethod
    def load(cls, path: str | Path) -> "TrainTable":
        with open(path, encoding="utf-8") as f:
            return cls(list(csv.DictReader(f)))

    def match(self, number: str = "", name: str = "", min_score: float = 0.82) -> TrainMatch:
        """Exact train number first (it is unambiguous). Fall back to fuzzy name matching, but only
        above a strict score, because wrongly naming a train is worse than leaving it blank."""
        number = (number or "").strip()
        if not number and re.fullmatch(r"\d{4,5}", (name or "").strip()):
            number = name.strip()  # the portal's "Train Name" cell is sometimes just a number
        if number:
            row = self.by_number.get(number.zfill(5))
            if row:
                return TrainMatch(row["number"].zfill(5), row["name"], "number")
            return TrainMatch(number.zfill(5), "", "unmatched", 0.0)  # real number, but not in the dataset
        q = _norm(name or "")
        if len(q) >= 5 and name.strip() != "-":
            scored = [(difflib.SequenceMatcher(None, q, n).ratio(), no) for n, no in self._names]
            best = max(s for s, _ in scored)
            if best >= min_score:
                nos = sorted({no for s, no in scored if s >= best - 1e-9})
                if len(nos) == 1:
                    return TrainMatch(nos[0], self.by_number[nos[0]]["name"], "name", round(best, 3))
                # up/down trains share a name ("Chennai Mail" = 12601 and 12602): keep the name, not a guessed number
                return TrainMatch("", self.by_number[nos[0]]["name"], "name_ambiguous", round(best, 3))
        return TrainMatch("", "", "unmatched", 0.0)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "trains.csv"
    print(f"{download(out)} trains -> {out}")
    st = out.with_name("stations.csv")
    print(f"{download_stations(st)} stations -> {st}")
    sys.exit(0)
