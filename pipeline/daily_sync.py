"""Daily job: pull new items from the RPF portal, detect claimed ones, archive them.

    python -m pipeline.daily_sync                 # real run (needs SUPABASE_* env vars)
    python -m pipeline.daily_sync --dry-run       # in-memory store, touches no files, no database
    python -m pipeline.daily_sync --no-db --backfill   # no database, but writes data/gallery + found_items.csv
    python -m pipeline.daily_sync --backfill      # first run: everything since params rpf.backfill_from
    python -m pipeline.daily_sync --full          # re-check ALL tracked items (the Sunday-night UTC run does this itself)

How "claimed" is detected
-------------------------
The portal has no "claimed" column. A claimed article is simply taken down. So an item is archived
(reason `removed_from_portal`) only when ALL of these hold:
  * its recovery date falls inside the date window THIS run actually fetched (so a short window can
    never make old items look "removed"),
  * it was absent from `claimed_after_missing_runs` runs in a row (a flaky page can't archive anything),
  * the run passed the sanity checks below.

Sanity checks - the run ABORTS (archives nothing, exit code 2) if the portal looks broken:
  * the page layout changed / HTTP error (raised by pipeline.rpf_portal),
  * zero articles came back although we are tracking active ones,
  * more than `max_missing_fraction` of tracked items vanished in one run.

It also warns (in the run log) when the portal's newest article is older than `stale_after_days`:
at the time of writing the portal had not published anything since 2025-03-05.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

from PIL import Image

from khoya.config import load_params, resolve
from khoya.stations import canonical_station
from pipeline.ingest import FIELDS, blur_whole, clean_image
from pipeline.rpf_portal import PortalRecord, fetch_range, make_client, parse_recovered_from
from pipeline.store import MemoryStore, SupabaseStore
from pipeline.trains import TrainTable

ABORT = 2


class SyncAborted(Exception):
    pass


def _row_from_record(rec: PortalRecord, trains: TrainTable, sensitive_cats: set[str], today: date, faces: int = 0) -> dict:
    info = parse_recovered_from(rec.recovered_from)
    # the number inside "Recovered from" is the reliable one; the Train Name cell is a fallback
    m = trains.match(info["train_no"], rec.train_text)
    train_name = m.name or (rec.train_text if rec.train_text not in ("", "-") and not rec.train_text.isdigit() else "")
    category = rec.property_type.strip().lower() or "others"
    return {
        "portal_key": rec.key, "recovery_date": rec.recovery_date.isoformat(), "rpf_post": rec.post,
        "train_no": m.number or info["train_no"], "train_name": train_name, "train_match": m.how,
        "coach": info["coach"], "station": canonical_station(info["station"]), "category": category,
        "recovered_from": rec.recovered_from, "custodian": rec.custodian, "custodian_contact": rec.contact,
        "sensitive": category in sensitive_cats, "people_detected": faces > 0, "image_path": f"{rec.key}.jpg",
        "first_seen": today.isoformat(), "last_seen": today.isoformat(), "missing_runs": 0,
    }


def _gallery_row(r: dict, source_url: str) -> dict:
    where = f"in coach {r['coach']} of train {r['train_no']}" if r["train_no"] and r["coach"] else "at the station"
    if r["train_name"]:
        where = where.replace(f"train {r['train_no']}", f"train {r['train_no']} {r['train_name']}".strip())
    note = f"{r['category'].capitalize()} recovered {where}" + (f" at {r['station']}" if r["station"] else "")
    note += f". Held by {r['custodian']}." if r["custodian"] else "."
    return {
        "item_id": "RP-" + r["portal_key"][:8].upper(), "image": f"RP-{r['portal_key'][:8].upper()}.jpg",
        "category": r["category"], "source": "rpf", "station": r["station"], "train_no": r["train_no"],
        "train_name": r["train_name"], "coach": r["coach"], "found_date": r["recovery_date"], "officer_note": note,
        "license": "Public notice, Railway Protection Force (Indian Railways)", "author": "RPF / Indian Railways",
        "source_url": source_url, "sensitive": "1" if r["sensitive"] else "", "custodian": r["custodian"],
        "portal_key": r["portal_key"],
    }


def run(store, fetch: Callable[[date, date], list[PortalRecord]], params: dict, *, today: date,
        trains: TrainTable, backfill: bool = False, full: bool = False, gallery_dir: Path | None = None,
        items_csv: Path | None = None, review_csv: Path | None = None, blocklist: set[str] | None = None,
        log=print) -> dict:
    cfg = params["rpf"]
    max_side = params["data"]["max_side"]
    if params["data"].get("blur_faces", True):
        try:
            import cv2  # noqa: F401
        except ImportError as e:  # without it, faces are never detected, so people photos would be published
            raise RuntimeError("opencv-python-headless is required for face detection (pip install -r "
                               "requirements-dev.txt); refusing to run without it") from e
    sensitive_cats = {c.lower() for c in cfg["sensitive_categories"]}
    run_log = {"status": "ok", "fetched": 0, "new_items": 0, "archived": 0, "note": ""}
    notes: list[str] = []

    active = {r["portal_key"]: r for r in store.list_active()}
    known = store.known_keys()

    # ---- 1. which dates to fetch
    if active:
        oldest = min(date.fromisoformat(str(r["recovery_date"])) for r in active.values())
        # Daily runs only re-check recent items (a full-history poll is ~190 MB of HTML). Older items are
        # re-checked by the weekly full sweep. Items outside the fetched window are never counted as missing.
        start = oldest if (full or backfill) else max(oldest, today - timedelta(days=int(cfg["poll_window_days"])))
    elif backfill or not known:
        start = date.fromisoformat(str(cfg["backfill_from"]))
    else:
        start = today - timedelta(days=2 * cfg["chunk_days"])
    run_log.update(window_from=start.isoformat(), window_to=today.isoformat())
    log(f"window {start} .. {today}  (tracking {len(active)} active items)")

    try:
        # ---- 2. fetch + sanity checks (anything wrong -> abort, archive nothing)
        records = fetch(start, today)
        run_log["fetched"] = len(records)
        seen = {r.key for r in records}
        in_window = [k for k, r in active.items() if start <= date.fromisoformat(str(r["recovery_date"])) <= today]
        # Only suspicious if we EXPECT articles: a daily run fetches the last 90 days, and a stale portal
        # legitimately returns nothing for that window while all tracked items are older.
        if in_window and not records:
            raise SyncAborted("portal returned 0 articles although tracked items fall in this window: "
                              "refusing to archive anything")
        missing = [k for k in in_window if k not in seen]
        if len(missing) >= 5 and len(missing) / max(1, len(in_window)) > cfg["max_missing_fraction"]:
            raise SyncAborted(f"{len(missing)} of {len(in_window)} tracked items vanished at once: "
                              "scrape looks broken, refusing to archive")
        newest = max((r.recovery_date for r in records), default=None)
        run_log["portal_newest"] = newest.isoformat() if newest else None
        if newest and (today - newest).days > cfg["stale_after_days"]:
            notes.append(f"portal stale: newest article is from {newest} ({(today - newest).days} days ago)")

        # ---- 3. new items -> clean photo -> private bucket + active table
        new_rows, new_images, skipped = [], {}, 0
        queued: set[str] = set()
        for rec in records:
            if rec.key in known or rec.key in queued:
                continue
            queued.add(rec.key)
            try:
                img, faces = clean_image(Image.open(io.BytesIO(rec.image)), max_side, params["data"].get("blur_faces", True))
            except Exception:
                skipped += 1  # no usable photo -> nothing for CLIP to match
                continue
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=88)  # PIL writes no EXIF, so GPS cannot survive
            row = _row_from_record(rec, trains, sensitive_cats, today, faces)
            store.put_image(row["image_path"], buf.getvalue())
            new_images[row["portal_key"]] = buf.getvalue()
            new_rows.append(row)
        if skipped:
            notes.append(f"{skipped} articles skipped (no readable photo)")
        store.upsert_active(new_rows)
        run_log["new_items"] = len(new_rows)

        # ---- 4. still-listed items: refresh last_seen, reset the missing counter
        refresh = [k for k in active if k in seen]
        if refresh:
            store.update_active(refresh, {"last_seen": today.isoformat(), "missing_runs": 0})

        # ---- 5. absent items: count a miss; archive once it reaches the threshold
        bump = {k: active[k]["missing_runs"] + 1 for k in missing}
        for n in set(bump.values()):
            store.update_active([k for k, v in bump.items() if v == n], {"missing_runs": n})
        to_archive = [k for k, n in bump.items() if n >= cfg["claimed_after_missing_runs"]]
        if to_archive:
            store.archive_items(to_archive, "removed_from_portal")
        if cfg.get("retention_days"):
            # Unclaimed articles are only held for `retention_days` (90 days = 3 months), after which the
            # railway disposes of them. Age alone decides this, so it also covers items first seen already
            # past retention (a historical backfill goes straight to the archive, never to the public gallery).
            cutoff = today - timedelta(days=int(cfg["retention_days"]))
            tracked = {**active, **{r["portal_key"]: r for r in new_rows}}
            old = [k for k, r in tracked.items()
                   if date.fromisoformat(str(r["recovery_date"])) < cutoff and k not in to_archive]
            if old:
                store.archive_items(old, "retention_expired")
                to_archive += old
        run_log["archived"] = len(to_archive)

        # ---- 6. rebuild the searchable gallery from the (now current) active set
        changed = bool(new_rows or to_archive)
        if gallery_dir is not None and items_csv is not None:
            changed = _sync_gallery(store, params, gallery_dir, items_csv, new_images, blocklist or set()) or changed
        if review_csv is not None:
            _write_review(review_csv, new_rows)
    except SyncAborted as e:
        run_log.update(status="aborted", note=str(e))
        store.log_run(_db_run(run_log))
        log(f"ABORTED: {e}")
        return {**run_log, "changed": False}
    except Exception as e:  # noqa: BLE001 - record the failure, then re-raise for the CI log
        run_log.update(status="failed", note=f"{type(e).__name__}: {e}"[:500])
        try:
            store.log_run(_db_run(run_log))
        except Exception:  # noqa: BLE001
            pass
        raise

    run_log["note"] = "; ".join(notes)
    store.log_run(_db_run(run_log))
    log(f"done: fetched={run_log['fetched']} new={run_log['new_items']} archived={run_log['archived']} {run_log['note']}")
    return {**run_log, "changed": changed}


def _db_run(r: dict) -> dict:
    keys = ("status", "window_from", "window_to", "fetched", "new_items", "archived", "portal_newest", "note")
    return {k: r.get(k) for k in keys}


def _sync_gallery(store, params: dict, gallery_dir: Path, items_csv: Path, new_images: dict, blocklist: set[str]) -> bool:
    """Make data/found_items.csv + data/gallery contain exactly: every non-RPF row (untouched) plus the
    `gallery_max_items` most recent active RPF items. Returns True if anything changed."""
    cfg = params["rpf"]
    gallery_dir.mkdir(parents=True, exist_ok=True)
    existing = []
    if items_csv.exists():
        with open(items_csv, encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
    others = [r for r in existing if r.get("source") != "rpf"]
    old_rpf = {r["portal_key"]: r for r in existing if r.get("source") == "rpf"}

    active = store.list_active()
    active.sort(key=lambda r: (str(r["recovery_date"]), r["portal_key"]), reverse=True)
    # Public gallery = recent items with a photo, EXCEPT photos showing people (mostly officer/claimant
    # handover shots; face blurring misses faces, so such photos are kept private) and blocklisted keys.
    ok = [r for r in active if r.get("image_path") and not r.get("people_detected") and r["portal_key"] not in blocklist]
    want = ok[: int(cfg["gallery_max_items"])]
    new_rows = []
    for r in want:
        row = _gallery_row({**r, "recovery_date": str(r["recovery_date"])}, params["rpf"]["portal_url"] + "/Lost&Found.jsp")
        dest = gallery_dir / row["image"]
        if not dest.exists():
            data = new_images.get(r["portal_key"]) or store.get_image(r["image_path"])
            if data is None:
                continue
            if r.get("sensitive"):
                # The gallery is committed to a public repo and served by the app: for cash, jewellery,
                # wallets and purses it gets ONLY a blurred copy. The sharp photo stays in the private bucket.
                data = blur_whole(data)
            dest.write_bytes(data)
        new_rows.append(row)
    keep_imgs = {r["image"] for r in new_rows}
    for r in old_rpf.values():
        if r["image"] not in keep_imgs and (gallery_dir / r["image"]).exists():
            (gallery_dir / r["image"]).unlink()

    before = json.dumps(sorted(old_rpf))
    with open(items_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(others + new_rows)
    return before != json.dumps(sorted(r["portal_key"] for r in new_rows))


def _write_review(path: Path, new_rows: list[dict]) -> None:
    """Trains we could not pin to a number: a human fills these in (or the dataset gets updated)."""
    bad = [r for r in new_rows if r["train_match"] in ("unmatched", "name_ambiguous")]
    existing = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
    cnt = Counter((r["train_no"], r["train_name"], r["train_match"]) for r in bad)
    for r in existing:
        cnt[(r["train_no"], r["train_name"], r["train_match"])] += int(r["count"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["train_no", "train_name", "train_match", "count"])
        for (no, name, how), n in sorted(cnt.items(), key=lambda kv: -kv[1]):
            w.writerow([no, name, how, n])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="in-memory store; writes no files and no database rows")
    ap.add_argument("--no-db", action="store_true", help="in-memory store but DO write the gallery/CSV files (local backfill)")
    ap.add_argument("--full", action="store_true", help="re-check every tracked item, not just the last poll_window_days")
    ap.add_argument("--backfill", action="store_true", help="fetch everything since params rpf.backfill_from")
    args = ap.parse_args()

    params = load_params()
    cfg = params["rpf"]
    d = params["data"]
    trains = TrainTable.load(resolve(params, "data/trains.csv"))
    store = MemoryStore() if (args.dry_run or args.no_db) else SupabaseStore()
    client = make_client()

    def fetch(a: date, b: date):
        return fetch_range(client, cfg["portal_url"], a, b, chunk_days=cfg["chunk_days"], delay_s=cfg["request_delay_s"])

    bl_path = resolve(params, "data/rpf_blocklist.txt")
    blocklist = {ln.split("#")[0].strip() for ln in bl_path.read_text().splitlines()} - {""} if bl_path.exists() else set()
    out = run(store, fetch, params, blocklist=blocklist, today=date.today(), trains=trains, backfill=args.backfill,
              full=args.full or date.today().weekday() == 6,
              gallery_dir=None if args.dry_run else resolve(params, d["gallery_dir"]),
              items_csv=None if args.dry_run else resolve(params, d["items_csv"]),
              review_csv=None if args.dry_run else resolve(params, "data/rpf_unmatched_trains.csv"))
    if gh := os.environ.get("GITHUB_OUTPUT"):
        with open(gh, "a") as f:
            f.write(f"changed={'true' if out['changed'] else 'false'}\nstatus={out['status']}\n")
    print(json.dumps({k: v for k, v in out.items() if k != "note"} | {"note": out["note"]}, indent=1))
    return ABORT if out["status"] == "aborted" else 0


if __name__ == "__main__":
    sys.exit(main())
