"""One spelling per station, everywhere.

The RPF portal writes stations its own way ("Ahmadabad", "Bhavnagar Trmus", "Bmby Church Gte",
"Lakshmibai Ngr") while the rest of the app uses "Ahmedabad", "Mumbai Central", ... Without
normalisation a passenger's station filter and the "same station" boost silently split between spellings.

    canonical_station("AHMADABAD JN")  ->  "Ahmedabad"
    canonical_station("Bmby Church Gte") -> "Mumbai Churchgate"

How a name is resolved (first hit wins):
  1. hand-written ALIASES (abbreviations and spelling variants the portal really uses),
  2. exact match against the national station list data/stations.csv (datameet/railways, CC0),
  3. fuzzy match against that list, only above a strict score,
  4. otherwise the tidied name is kept as is (never an invented one).

PREFERRED pins the display name for stations the app already used before this module existed
(e.g. "Pune Junction", "Mumbai CSMT"), so existing data and links keep working.
"""

from __future__ import annotations

import csv
import difflib
import re
from functools import lru_cache
from pathlib import Path

STATIONS_CSV = Path(__file__).resolve().parent.parent / "data" / "stations.csv"

# Words that only say what kind of station it is. Dropped when comparing ("AHMEDABAD JN" == "Ahmedabad").
_SUFFIX = {"jn", "junction", "jct", "cantt", "cant", "terminus", "terminal", "trmus", "term", "bg", "mg", "city"}
_EXPAND = {"ngr": "nagar", "gte": "gate", "bmby": "mumbai", "bombay": "mumbai", "stn": "station", "rd": "road",
           "ctrl": "central", "cntl": "central", "dr": "dr"}

# key (see station_key) -> display name already used by the app
PREFERRED = {
    "mumbai central": "Mumbai Central", "mumbai csmt": "Mumbai CSMT", "pune": "Pune Junction",
    "ahmedabad": "Ahmedabad", "borivali": "Borivali", "dadar": "Dadar", "kalyan": "Kalyan",
    "lonavala": "Lonavala", "surat": "Surat", "thane": "Thane", "vadodara": "Vadodara",
}

# Spelling variants / abbreviations -> display name. Keys go through station_key() before lookup.
ALIASES = {
    "ahmadabad": "Ahmedabad", "amdavad": "Ahmedabad", "baroda": "Vadodara", "bct": "Mumbai Central",
    "bombay central": "Mumbai Central", "cst": "Mumbai CSMT", "csmt": "Mumbai CSMT", "vt": "Mumbai CSMT",
    "mumbai cst": "Mumbai CSMT", "bombay vt": "Mumbai CSMT", "pune junction": "Pune Junction",
    "bmby church gte": "Mumbai Churchgate", "bombay church gate": "Mumbai Churchgate",
    "churchgate": "Mumbai Churchgate", "mumbai church gate": "Mumbai Churchgate",
    "burdwan": "Bardhaman", "bardhman": "Bardhaman", "calcutta": "Kolkata", "madras": "Chennai Central",
    "chennai": "Chennai Central", "mandasor": "Mandsaur", "tiruchchirappalli": "Tiruchirappalli",
    "trichy": "Tiruchirappalli", "chittaurgarh": "Chittaurgarh", "chittorgarh": "Chittaurgarh",
    "dr ambedkar nagar": "Dr. Ambedkar Nagar", "lakshmibai ngr": "Lakshmibai Nagar",
}


def station_key(name: str) -> str:
    """Lowercase, no punctuation, abbreviations expanded, 'JN/TERMINUS/...' dropped."""
    s = re.sub(r"[^a-z0-9 ]+", " ", (name or "").lower())
    words = [_EXPAND.get(w, w) for w in s.split()]
    words = [w for w in words if w not in _SUFFIX] or words
    return " ".join(words)


def _display(name: str) -> str:
    """'AHMEDABAD JN' -> 'Ahmedabad'; keeps an all-caps abbreviation like 'CSMT' intact."""
    words = [w for w in re.split(r"\s+", (name or "").strip()) if w]
    kept = [w for w in words if w.lower().strip(".") not in _SUFFIX] or words
    return " ".join(w.capitalize() if len(w) > 4 or not w.isupper() else w.capitalize() for w in kept)


@lru_cache(maxsize=1)
def _table() -> dict[str, str]:
    """station_key -> display name, from data/stations.csv (empty if the file is missing)."""
    out: dict[str, str] = {}
    if STATIONS_CSV.exists():
        with open(STATIONS_CSV, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out.setdefault(station_key(r["name"]), _display(r["name"]))
    return out


_ALIAS_BY_KEY = {station_key(k): v for k, v in ALIASES.items()}


def canonical_station(name: str | None, min_score: float = 0.92) -> str:
    raw = (name or "").strip()
    if not raw:
        return ""
    key = station_key(raw)
    if key in _ALIAS_BY_KEY:
        return _ALIAS_BY_KEY[key]
    if key in PREFERRED:
        return PREFERRED[key]
    table = _table()
    if key in table:
        return table[key]
    if len(key) >= 6 and table:
        best = difflib.get_close_matches(key, table.keys(), n=1, cutoff=min_score)
        if best:
            return PREFERRED.get(best[0], table[best[0]])
    return _display(raw)
