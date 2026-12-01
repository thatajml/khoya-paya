"""Build a LOCAL evaluation gallery of real RPF photos (never committed, never deployed).

    python -m pipeline.build_eval_gallery --since 2024-01-01

Why: the production gallery is seed photos only (real items are archived after 90 days), so it cannot
tell us how CLIP does on the real domain. This writes data/eval_gallery/ (git-ignored) with:
    items.csv   same columns as found_items.csv
    <id>.jpg    cleaned photo (EXIF stripped, faces blurred); photos with a detected face are skipped entirely

Same privacy rules as the daily sync: no people, sensitive categories blurred, no phone numbers.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from datetime import date

from PIL import Image

from khoya.config import load_params, resolve
from khoya.stations import canonical_station  # noqa: F401  (used through _row_from_record)
from pipeline.daily_sync import _gallery_row, _row_from_record
from pipeline.ingest import FIELDS, blur_whole, clean_image
from pipeline.rpf_portal import fetch_range, make_client
from pipeline.trains import TrainTable


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2024-01-01")
    ap.add_argument("--until", default="2025-03-31")
    args = ap.parse_args()

    params = load_params()
    cfg = params["rpf"]
    out_dir = resolve(params, "data/eval_gallery")
    out_dir.mkdir(parents=True, exist_ok=True)
    trains = TrainTable.load(resolve(params, "data/trains.csv"))
    sensitive = {c.lower() for c in cfg["sensitive_categories"]}

    client = make_client()
    records = fetch_range(client, cfg["portal_url"], date.fromisoformat(args.since), date.fromisoformat(args.until),
                          chunk_days=cfg["chunk_days"], delay_s=cfg["request_delay_s"])
    rows, seen, people, nophoto = [], set(), 0, 0
    for rec in records:
        if rec.key in seen:
            continue
        seen.add(rec.key)
        try:
            img, faces = clean_image(Image.open(io.BytesIO(rec.image)), params["data"]["max_side"], True)
        except Exception:  # noqa: BLE001
            nophoto += 1
            continue
        if faces:
            people += 1
            continue
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=88)
        r = _row_from_record(rec, trains, sensitive, date.today(), faces)
        row = _gallery_row({**r, "recovery_date": r["recovery_date"]}, "local-eval")
        (out_dir / row["image"]).write_bytes(blur_whole(buf.getvalue()) if r["sensitive"] else buf.getvalue())
        rows.append(row)

    with open(out_dir / "items.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} real items -> {out_dir}  (skipped: {people} with people, {nophoto} without a photo)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
