"""RPF portal scraper, train matching and the daily claimed/archive logic - no network, no database."""

from __future__ import annotations

import base64
import csv
import io
from datetime import date, timedelta

import pytest
from PIL import Image

from pipeline.daily_sync import run
from pipeline.rpf_portal import PortalRecord, parse_page, parse_recovered_from, windows
from pipeline.store import MemoryStore
from pipeline.trains import TrainTable

TODAY = date(2026, 12, 1)


def jpeg(color=(200, 30, 30), size=(64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


def page(rows: list[tuple]) -> str:
    """rows: (post, train, image_bytes, 'dd/mm/yyyy', recovered_from, prop, custodian, contact)"""
    body = "".join(
        f"<tr><td>{i}</td><td> {p} </td><td> {t} </td><td class='imageContainer'>"
        f"<img src=\"data:image/jpeg;base64,{base64.b64encode(img).decode()}\"></td>"
        f"<td>{d}</td><td>{rf}</td><td>{pt}</td><td>{c}</td><td>{ph}</td></tr>"
        for i, (p, t, img, d, rf, pt, c, ph) in enumerate(rows, 1))
    return ("<html><datalist><option value='X'></datalist><table class=\"table table-bordered\">"
            "<tr><th>Sr. No</th><th>Recovery Date</th></tr>" + body + "</table></html>")


def rec(color=(200, 30, 30), d=date(2026, 11, 20), post="WESTERN RAILWAY/RATLAM/Ratlam Post", cat="Bag",
        rf="Article Recovered from B4/66 in Train 19316 at RATLAM JN", train="19316") -> PortalRecord:
    return PortalRecord(post=post, train_text=train, recovery_date=d, recovered_from=rf, property_type=cat,
                        custodian="RTM (LPO)", contact="9876543210", image=jpeg(color))


PARAMS = {
    "data": {"max_side": 64, "blur_faces": False},
    "rpf": {"portal_url": "https://example.test/RPF", "backfill_from": "2026-01-01", "chunk_days": 31,
            "claimed_after_missing_runs": 3, "poll_window_days": 90, "max_missing_fraction": 0.5, "stale_after_days": 60,
            "retention_days": None, "gallery_max_items": 2, "sensitive_categories": ["cash", "wallet"]},
}


@pytest.fixture
def trains(tmp_path):
    p = tmp_path / "trains.csv"
    p.write_text("number,name,type,from_station,to_station\n12352,Danapur- Howrah Express,Exp,,\n"
                 "12008,Mysore - Chennai Cent Shatabdi Express,Shtb,,\n"
                 "12601,Chennai Mail,Mail,,\n12602,Chennai Mail,Mail,,\n")
    return TrainTable.load(p)


# ------------------------------------------------------------------ parsing
def test_parse_page_reads_every_column():
    html = page([("EASTERN RAILWAY/Howrah/Howrah Central", "RJPB HWH EXPRESS", jpeg(), "01/03/2025",
                  "Article Recovered from S/6 in Train 12352[class: SL] at HOWRAH JN", "Bag",
                  "RPF Custody(EASTERN RAILWAY/Howrah/Howrah Central)", "0")])
    [r] = parse_page(html)
    assert r.post == "EASTERN RAILWAY/Howrah/Howrah Central"
    assert r.recovery_date == date(2025, 3, 1) and r.property_type == "Bag"
    assert r.image[:2] == b"\xff\xd8"  # a real JPEG came out of the data-URI


def test_parse_page_rejects_a_page_that_is_not_the_portal():
    with pytest.raises(ValueError):
        parse_page("<html><h1>Something went wrong!</h1></html>")  # error page must not mean "0 items"


@pytest.mark.parametrize("text,expected", [
    ("Article Recovered from S/6 in Train 12352[class: SL] at HOWRAH JN",
     {"train_no": "12352", "coach": "S/6", "klass": "SL", "station": "Howrah"}),
    ("Article Recovered from B4/66-67 in Train 19316 at RATLAM JN",
     {"train_no": "19316", "coach": "B4/66-67", "klass": "", "station": "Ratlam"}),
    ("Article Recovered at Railway Premises at CHENNAI CENTRAL",
     {"train_no": "", "coach": "", "klass": "", "station": "Chennai Central"}),
    ("Article Recovered from C4 in Train 20912 at INDORE JN BG",
     {"train_no": "20912", "coach": "C4", "klass": "", "station": "Indore"}),
    ("garbage", {"train_no": "", "coach": "", "klass": "", "station": ""}),
])
def test_parse_recovered_from(text, expected):
    assert parse_recovered_from(text) == expected


def test_key_is_stable_and_does_not_depend_on_row_position():
    a, b = rec(), rec()
    assert a.key == b.key
    assert rec(color=(0, 0, 255)).key != a.key          # different photo
    assert rec(d=date(2026, 11, 21)).key != a.key      # different date


def test_windows_cover_the_range_without_gaps():
    w = windows(date(2026, 1, 1), date(2026, 3, 15), 31)
    assert w[0][0] == date(2026, 1, 1) and w[-1][1] == date(2026, 3, 15)
    assert all(w[i][1] + timedelta(days=1) == w[i + 1][0] for i in range(len(w) - 1))


# ------------------------------------------------------------------ train matching
def test_train_matching(trains):
    assert trains.match("12352", "").how == "number"
    assert trains.match("", "12008").name.startswith("Mysore")       # number hiding in the name cell
    unknown = trains.match("19316", "")                              # real but newer than the dataset
    assert unknown.how == "unmatched" and unknown.number == "19316"
    amb = trains.match("", "CHENNAI MAIL")                           # up/down trains share a name
    assert amb.how == "name_ambiguous" and amb.number == ""
    assert trains.match("", "-").how == "unmatched"


# ------------------------------------------------------------------ daily sync
def fetcher(records):
    return lambda a, b: [r for r in records if a <= r.recovery_date <= b]


def sync(store, records, trains, **kw):
    return run(store, fetcher(records), PARAMS, today=kw.pop("today", TODAY), trains=trains, log=lambda *_: None, **kw)


def test_first_run_ingests_items_with_private_fields_in_db_only(trains, tmp_path):
    store = MemoryStore()
    out = sync(store, [rec(), rec(color=(0, 255, 0), cat="Cash", d=date(2026, 11, 22))], trains, backfill=True,
               gallery_dir=tmp_path / "g", items_csv=tmp_path / "items.csv")
    assert out["status"] == "ok" and out["new_items"] == 2 and out["changed"]
    rows = list(csv.DictReader(open(tmp_path / "items.csv")))
    assert {r["category"] for r in rows} == {"bag", "cash"}
    assert [r for r in rows if r["category"] == "cash"][0]["sensitive"] == "1"
    csv_text = (tmp_path / "items.csv").read_text()
    assert "9876543210" not in csv_text                                # phone number never reaches the repo
    assert any("9876543210" in r["custodian_contact"] for r in store.active.values())  # but is in the private DB
    assert all(r["image_path"] in store.images for r in store.active.values())
    for f in (tmp_path / "g").glob("*.jpg"):                           # no EXIF -> no GPS
        assert not Image.open(f).getexif()


def test_rerun_with_same_data_changes_nothing(trains, tmp_path):
    store, recs = MemoryStore(), [rec()]
    sync(store, recs, trains, backfill=True, gallery_dir=tmp_path / "g", items_csv=tmp_path / "i.csv")
    out = sync(store, recs, trains, gallery_dir=tmp_path / "g", items_csv=tmp_path / "i.csv")
    assert out["new_items"] == 0 and out["archived"] == 0 and out["changed"] is False


def test_item_is_archived_only_after_three_consecutive_missing_runs(trains):
    a, b = rec(), rec(color=(0, 0, 255), d=date(2026, 11, 25))
    store = MemoryStore()
    sync(store, [a, b], trains, backfill=True)
    key = a.key
    for run_no in (1, 2):                                              # `a` disappears from the portal
        out = sync(store, [b], trains)
        assert out["archived"] == 0 and key in store.active and store.active[key]["missing_runs"] == run_no
    out = sync(store, [b], trains)
    assert out["archived"] == 1 and key in store.archive and key not in store.active
    assert store.archive[key]["archive_reason"] == "removed_from_portal"
    assert b.key in store.active                                       # the other item is untouched


def test_item_that_reappears_resets_its_counter(trains):
    a, b = rec(), rec(color=(0, 0, 255), d=date(2026, 11, 25))
    store = MemoryStore()
    sync(store, [a, b], trains, backfill=True)
    sync(store, [b], trains)
    assert store.active[a.key]["missing_runs"] == 1
    sync(store, [a, b], trains)
    assert store.active[a.key]["missing_runs"] == 0


def test_daily_run_polls_only_recent_items_but_full_sweep_reaches_back(trains):
    """An item outside the fetched window must never look 'removed'; only a full sweep re-checks it."""
    old, new = rec(d=date(2026, 6, 1)), rec(color=(0, 0, 255), d=date(2026, 11, 25))
    store = MemoryStore()
    sync(store, [old, new], trains, backfill=True)
    windows_seen = []

    def spy(a, b):
        windows_seen.append(a)
        return [r for r in (new,) if a <= r.recovery_date <= b]     # `old` has been taken down from the portal
    for _ in range(5):                                             # five daily runs: window = last 90 days
        out = run(store, spy, PARAMS, today=TODAY, trains=trains, log=lambda *_: None)
    assert set(windows_seen) == {TODAY - timedelta(days=90)}
    assert out["archived"] == 0 and old.key in store.active and store.active[old.key]["missing_runs"] == 0
    for _ in range(3):                                             # three weekly sweeps: window reaches June
        out = run(store, spy, PARAMS, today=TODAY, trains=trains, full=True, log=lambda *_: None)
    assert old.key in store.archive and new.key in store.active


def test_empty_feed_aborts_and_archives_nothing(trains):
    store = MemoryStore()
    sync(store, [rec()], trains, backfill=True)
    for _ in range(4):
        out = sync(store, [], trains)
        assert out["status"] == "aborted" and out["archived"] == 0
    assert len(store.active) == 1 and not store.archive
    assert store.runs[-1]["status"] == "aborted"


def test_mass_disappearance_aborts(trains):
    recs = [rec(color=(i * 20, 0, 0), d=date(2026, 11, 1 + i)) for i in range(10)]
    store = MemoryStore()
    sync(store, recs, trains, backfill=True)
    for _ in range(4):
        out = sync(store, recs[:2], trains)       # 8 of 10 vanish at once = broken scrape, not 8 claims
        assert out["status"] == "aborted"
    assert len(store.active) == 10 and not store.archive


def test_gallery_keeps_only_the_most_recent_n_and_leaves_seed_rows_alone(trains, tmp_path):
    seed = tmp_path / "items.csv"
    seed.write_text("item_id,image,category,source\nFI-AAAAAA,FI-AAAAAA.jpg,backpack,commons\n")
    recs = [rec(color=(10 * i, 0, 0), d=date(2026, 11, 1 + i)) for i in range(4)]
    store = MemoryStore()
    sync(store, recs, trains, backfill=True, gallery_dir=tmp_path / "g", items_csv=seed)
    rows = list(csv.DictReader(open(seed)))
    assert rows[0]["item_id"] == "FI-AAAAAA"                           # seed row untouched
    rpf = [r for r in rows if r["source"] == "rpf"]
    assert len(rpf) == 2 and sorted(r["found_date"] for r in rpf) == ["2026-11-03", "2026-11-04"]
    assert len(list((tmp_path / "g").glob("RP-*.jpg"))) == 2


def test_unmatched_trains_land_in_the_review_file(trains, tmp_path):
    store = MemoryStore()
    sync(store, [rec()], trains, backfill=True, review_csv=tmp_path / "review.csv")
    rows = list(csv.DictReader(open(tmp_path / "review.csv")))
    assert rows and rows[0]["train_no"] == "19316" and rows[0]["train_match"] == "unmatched"


def test_stale_portal_is_flagged_in_the_run_log(trains):
    store = MemoryStore()
    params = {**PARAMS, "rpf": {**PARAMS["rpf"], "backfill_from": "2025-01-01"}}
    out = run(store, fetcher([rec(d=date(2025, 3, 5))]), params, today=TODAY, trains=trains, backfill=True,
              log=lambda *_: None)
    assert "portal stale" in out["note"] and out["portal_newest"] == "2025-03-05"


def test_photos_with_people_and_blocklisted_keys_stay_out_of_the_gallery(trains, tmp_path):
    a, b, c = rec(), rec(color=(0, 255, 0), d=date(2026, 11, 21)), rec(color=(0, 0, 255), d=date(2026, 11, 22))
    store = MemoryStore()
    sync(store, [a, b, c], trains, backfill=True, gallery_dir=tmp_path / "g", items_csv=tmp_path / "i.csv")
    store.active[a.key]["people_detected"] = True          # as set when a face is detected in the photo
    out = sync(store, [a, b, c], trains, gallery_dir=tmp_path / "g", items_csv=tmp_path / "i.csv", blocklist={b.key})
    keys = {r["portal_key"] for r in csv.DictReader(open(tmp_path / "i.csv"))}
    assert keys == {c.key} and out["changed"]
    assert a.key in store.active and f"{a.key}.jpg" in store.images   # still held privately, just not public
    assert [f.name for f in (tmp_path / "g").glob("RP-*.jpg")] == [f"RP-{c.key[:8].upper()}.jpg"]


def test_daily_run_on_a_stale_portal_is_ok_not_aborted(trains):
    """Regression: all tracked items are older than the 90-day daily window, so the portal legitimately returns
    nothing. That must be a quiet 'ok', not an abort (which would turn the workflow red six days out of seven)."""
    params = {**PARAMS, "rpf": {**PARAMS["rpf"], "backfill_from": "2025-01-01"}}
    store, old = MemoryStore(), rec(d=date(2025, 3, 5))
    run(store, fetcher([old]), params, today=TODAY, trains=trains, backfill=True, log=lambda *_: None)
    for _ in range(5):
        out = run(store, fetcher([old]), params, today=TODAY, trains=trains, log=lambda *_: None)
        assert out["status"] == "ok" and out["archived"] == 0
    assert old.key in store.active and store.active[old.key]["missing_runs"] == 0


def test_sensitive_items_only_ever_get_a_blurred_copy_in_the_public_gallery(trains, tmp_path):
    import numpy as np
    sharp = PortalRecord(post="P", train_text="-", recovery_date=date(2026, 11, 20), custodian="X", contact="1",
                         recovered_from="Article Recovered at Railway Premises at DADAR", property_type="Cash",
                         image=_striped())
    store = MemoryStore()
    sync(store, [sharp], trains, backfill=True, gallery_dir=tmp_path / "g", items_csv=tmp_path / "i.csv")
    [f] = list((tmp_path / "g").glob("RP-*.jpg"))
    edge = lambda b: np.abs(np.diff(np.asarray(Image.open(io.BytesIO(b)).convert("L"), dtype=float), axis=1)).mean()  # noqa: E731
    assert edge(f.read_bytes()) < 0.3 * edge(store.images[f"{sharp.key}.jpg"])   # gallery copy is blurred, private copy sharp


def _striped() -> bytes:
    img = Image.new("RGB", (64, 64))
    for x in range(64):
        for y in range(64):
            img.putpixel((x, y), (255, 255, 255) if (x // 2) % 2 else (0, 0, 0))
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=95); return buf.getvalue()


def test_missing_face_detector_fails_closed(trains, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "cv2", None)       # import cv2 -> ImportError
    params = {**PARAMS, "data": {**PARAMS["data"], "blur_faces": True}}
    with pytest.raises(RuntimeError, match="face detection"):
        run(MemoryStore(), fetcher([]), params, today=TODAY, trains=trains, log=lambda *_: None)


# ------------------------------------------------------------------ station names
@pytest.mark.parametrize("raw,expected", [
    ("Ahmadabad", "Ahmedabad"), ("AHMEDABAD JN", "Ahmedabad"), ("Ahmedabad", "Ahmedabad"),
    ("Bmby Church Gte", "Mumbai Churchgate"), ("Bhavnagar Trmus", "Bhavnagar"),
    ("Lakshmibai Ngr", "Lakshmibai Nagar"), ("Mandasor", "Mandsaur"), ("Tiruchchirappalli", "Tiruchirappalli"),
    ("Pune", "Pune Junction"), ("Pune Junction", "Pune Junction"), ("CST", "Mumbai CSMT"),
    ("Mumbai Central", "Mumbai Central"), ("", ""),
    ("Some Tiny Halt", "Some Tiny Halt"),          # unknown: tidied, never invented
])
def test_canonical_station(raw, expected):
    from khoya.stations import canonical_station
    assert canonical_station(raw) == expected


def test_portal_station_spellings_are_normalised_in_the_database_row(trains):
    store = MemoryStore()
    sync(store, [rec(rf="Article Recovered at Railway Premises at AHMADABAD JN")], trains, backfill=True)
    assert [r["station"] for r in store.active.values()] == ["Ahmedabad"]


def test_search_text_understands_station_variants():
    from khoya.query import parse_query
    q = parse_query("black bag lost near Ahmadabad", ["Ahmedabad", "Surat"])
    assert q.station == "Ahmedabad" and "ahmadabad" not in (q.clip_text or "")


# ------------------------------------------------------------------ 90-day retention
def test_items_older_than_the_retention_period_go_straight_to_the_archive(trains, tmp_path):
    params = {**PARAMS, "rpf": {**PARAMS["rpf"], "retention_days": 90, "backfill_from": "2026-01-01"}}
    old, fresh = rec(d=date(2026, 6, 1)), rec(color=(0, 0, 255), d=date(2026, 11, 20))   # 183 and 11 days old
    store = MemoryStore()
    out = run(store, fetcher([old, fresh]), params, today=TODAY, trains=trains, backfill=True, log=lambda *_: None,
              gallery_dir=tmp_path / "g", items_csv=tmp_path / "i.csv")
    assert out["archived"] == 1 and store.archive[old.key]["archive_reason"] == "retention_expired"
    assert fresh.key in store.active and old.key not in store.active
    assert [r["portal_key"] for r in csv.DictReader(open(tmp_path / "i.csv"))] == [fresh.key]   # never public
    assert f"{old.key}.jpg" in store.images                                                     # kept for the archive
    again = run(store, fetcher([old, fresh]), params, today=TODAY, trains=trains, log=lambda *_: None)
    assert again["new_items"] == 0 and again["archived"] == 0                                   # not re-added next run
