"""Client + parser for the RPF "List of Lost & Found Articles" page.

    https://rpf.indianrailways.gov.in/RPF/Lost&Found.jsp?DateFrom=YYYY-MM-DD&DateTo=YYYY-MM-DD

The page is server-rendered HTML (no JavaScript needed, so no Firecrawl): one table row per
article, with the photo embedded as a base64 data-URI. Columns:

    Sr. No | RPF post | Train name | Photo | Recovery date | Recovered from | Property type
    | Custodian | Custodian contact

Things worth knowing (found by probing the live site):
  * The server only speaks TLS 1.2 with AES128-GCM-SHA256 (no forward secrecy). Python's OpenSSL
    refuses that by default, so we enable that one cipher for this client only. Certificate and
    hostname verification stay ON.
  * "Train name" is free text: often "-", sometimes a bare number, sometimes an abbreviation.
    The reliable fields are inside "Recovered from", e.g.
    "Article Recovered from S/6 in Train 12352[class: SL] at HOWRAH JN".
  * "Sr. No" is just the row position, so it is useless as an ID. We key on image bytes + post + date.
"""

from __future__ import annotations

import base64
import hashlib
import html as htmllib
import re
import ssl
import time
from dataclasses import dataclass, field
from datetime import date, timedelta

import httpx

USER_AGENT = "KhoyaPaya/0.1 (lost-and-found research project; polite crawler, 1 request / 2 s)"
_TABLE_MARK = "table table-bordered"


@dataclass
class PortalRecord:
    post: str                 # "WESTERN RAILWAY/RATLAM/Ratlam Post"
    train_text: str           # raw "Train Name" cell
    recovery_date: date
    recovered_from: str       # raw sentence
    property_type: str        # "Bag", "Mobile Phone", ...
    custodian: str            # "RPF Custody(...)", "MAS(LPO)"
    contact: str              # custodian phone: kept out of the repo, stored only in the private DB
    image: bytes = field(repr=False, default=b"")

    @property
    def key(self) -> str:
        """Stable across runs and row re-ordering: image bytes + post + date."""
        h = hashlib.sha256(self.image)
        h.update(f"|{self.post}|{self.recovery_date.isoformat()}".encode())
        return h.hexdigest()[:16]


def make_client() -> httpx.Client:
    ctx = ssl.create_default_context()  # verification on
    ctx.set_ciphers("DEFAULT:AES128-GCM-SHA256:@SECLEVEL=0")  # the only suite the server offers
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=300, follow_redirects=True, verify=ctx)


# ---------------------------------------------------------------- parsing
def _text(cell: str) -> str:
    return re.sub(r"\s+", " ", htmllib.unescape(re.sub(r"<[^>]+>", " ", cell))).strip()


def parse_page(page: str) -> list[PortalRecord]:
    """Parse one results page. Raises ValueError if the page doesn't look like the portal at all
    (so a redesigned or error page can never be mistaken for "no articles")."""
    start = page.find(_TABLE_MARK)
    if start < 0 or "Recovery Date" not in page:
        raise ValueError("portal page has no results table - layout changed or server error")
    table = re.sub(r"<script.*?</script>|<datalist.*?</datalist>", "", page[start:], flags=re.S)
    out = []
    for row in re.findall(r"<tr.*?</tr>", table, flags=re.S)[1:]:
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)
        if len(cells) < 9:
            continue
        m = re.search(r'src="data:image/[a-z]+;base64,([^"]+)"', cells[3])
        try:
            d, mo, y = _text(cells[4]).split("/")
            rec_date = date(int(y), int(mo), int(d))
        except ValueError:
            continue
        out.append(PortalRecord(
            post=_text(cells[1]), train_text=_text(cells[2]), recovery_date=rec_date,
            recovered_from=_text(cells[5]), property_type=_text(cells[6]), custodian=_text(cells[7]),
            contact=_text(cells[8]), image=base64.b64decode(m.group(1)) if m else b"",
        ))
    return out


_FROM = re.compile(
    r"Recovered\s+from\s+(?P<coach>.+?)\s+in\s+Train\s+(?P<no>\d{4,5})(?:\s*\[class:\s*(?P<klass>[^\]]*)\])?"
    r"(?:\s+at\s+(?P<station>.+))?$", re.I)
_PREMISES = re.compile(r"Recovered\s+at\s+Railway\s+Premises\s+at\s+(?P<station>.+)$", re.I)
_AT = re.compile(r"\bat\s+(?P<station>[A-Z][A-Za-z .&'/-]+)$")


def parse_recovered_from(text: str) -> dict:
    """-> {train_no, coach, klass, station}; missing parts are ''."""
    out = {"train_no": "", "coach": "", "klass": "", "station": ""}
    t = text.strip()
    if m := _FROM.search(t):
        out.update(train_no=m["no"].zfill(5), coach=m["coach"].strip(), klass=(m["klass"] or "").strip(),
                   station=(m["station"] or "").strip())
    elif m := _PREMISES.search(t):
        out["station"] = m["station"].strip()
    elif m := _AT.search(t):
        out["station"] = m["station"].strip()
    out["station"] = _tidy_station(out["station"])
    return out


def _tidy_station(s: str) -> str:
    s = re.sub(r"\s+(JN|JUNCTION)\b\.?", "", s, flags=re.I)        # "HOWRAH JN" -> "Howrah"
    s = re.sub(r"\s+(BG|MG|CANTT|TERMINUS)\b\.?$", "", s, flags=re.I)  # "INDORE JN BG" -> "Indore"
    return s.strip().title()


# ---------------------------------------------------------------- fetching
def windows(start: date, end: date, days: int) -> list[tuple[date, date]]:
    out, cur = [], start
    while cur <= end:
        nxt = min(cur + timedelta(days=days - 1), end)
        out.append((cur, nxt))
        cur = nxt + timedelta(days=1)
    return out


def fetch_range(client: httpx.Client, base_url: str, start: date, end: date, *, chunk_days: int = 31,
                delay_s: float = 2.0, log=print) -> list[PortalRecord]:
    """Fetch every article recovered in [start, end], one polite request per chunk.
    Any HTTP/parse failure raises: the caller must treat a partial fetch as a failed run."""
    records: list[PortalRecord] = []
    for i, (a, b) in enumerate(windows(start, end, chunk_days)):
        if i:
            time.sleep(delay_s)
        r = client.get(f"{base_url}/Lost&Found.jsp", params={"DateFrom": a.isoformat(), "DateTo": b.isoformat()})
        r.raise_for_status()
        got = parse_page(r.text)
        log(f"  {a}..{b}: {len(got)} articles ({len(r.content) // 1024} KB)")
        records += got
    return records
