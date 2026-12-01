"""Storage for the active set and the archive.

SupabaseStore talks to Supabase's REST (PostgREST) and Storage APIs over plain httpx, so there is
no extra SDK dependency. MemoryStore has the same interface for tests and `--dry-run`.

Needs two environment variables (GitHub Actions secrets; never put them in the Vercel app):
    SUPABASE_URL                 https://<project-ref>.supabase.co
    SUPABASE_SERVICE_ROLE_KEY    bypasses row level security; treat like a root password
"""

from __future__ import annotations

import os
from datetime import date

import httpx

BUCKET = "rpf-images"


class MemoryStore:
    def __init__(self):
        self.active: dict[str, dict] = {}
        self.archive: dict[str, dict] = {}
        self.images: dict[str, bytes] = {}
        self.runs: list[dict] = []

    def list_active(self) -> list[dict]:
        return [dict(r) for r in self.active.values()]

    def upsert_active(self, rows: list[dict]) -> None:
        for r in rows:
            self.active[r["portal_key"]] = {**self.active.get(r["portal_key"], {}), **r}

    def update_active(self, keys: list[str], fields: dict) -> None:
        for k in keys:
            if k in self.active:
                self.active[k].update(fields)

    def archive_items(self, keys: list[str], reason: str) -> None:
        for k in keys:
            row = self.active.pop(k, None)
            if row:
                self.archive[k] = {**row, "archive_reason": reason}

    def insert_archive(self, rows: list[dict], reason: str) -> None:
        for r in rows:
            self.archive[r["portal_key"]] = {**r, "archive_reason": reason}

    def known_keys(self) -> set[str]:
        return set(self.active) | set(self.archive)

    def put_image(self, path: str, data: bytes) -> None:
        self.images[path] = data

    def get_image(self, path: str) -> bytes | None:
        return self.images.get(path)

    def log_run(self, run: dict) -> None:
        self.runs.append(run)


class SupabaseStore:
    def __init__(self, url: str | None = None, key: str | None = None):
        url = url or os.environ.get("SUPABASE_URL", "")
        key = key or os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
        if not url or not key:
            raise RuntimeError("Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY (or run with --dry-run).")
        self.base = url.rstrip("/")
        self.http = httpx.Client(
            timeout=60,
            headers={"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"})

    # --- rows
    def _rest(self, method: str, table: str, *, params=None, json=None, prefer: str = "") -> httpx.Response:
        headers = {"Prefer": prefer} if prefer else {}
        r = self.http.request(method, f"{self.base}/rest/v1/{table}", params=params, json=json, headers=headers)
        r.raise_for_status()
        return r

    def list_active(self) -> list[dict]:
        out, offset = [], 0
        while True:  # PostgREST pages at 1000 rows
            rows = self._rest("GET", "items_active", params={"select": "*", "limit": 1000, "offset": offset,
                                                             "order": "portal_key"}).json()
            out += rows
            if len(rows) < 1000:
                return out
            offset += 1000

    def upsert_active(self, rows: list[dict]) -> None:
        for i in range(0, len(rows), 200):
            self._rest("POST", "items_active", json=rows[i:i + 200], params={"on_conflict": "portal_key"},
                       prefer="resolution=merge-duplicates,return=minimal")

    def update_active(self, keys: list[str], fields: dict) -> None:
        """Partial update (PATCH). Not an upsert: Postgres checks NOT NULL on the proposed row first."""
        for i in range(0, len(keys), 100):
            in_list = "in.(" + ",".join(keys[i:i + 100]) + ")"
            self._rest("PATCH", "items_active", params={"portal_key": in_list}, json=fields, prefer="return=minimal")

    def insert_archive(self, rows: list[dict], reason: str) -> None:
        payload = [{**r, "archive_reason": reason} for r in rows]
        for i in range(0, len(payload), 200):
            self._rest("POST", "items_archive", json=payload[i:i + 200], params={"on_conflict": "portal_key"},
                       prefer="resolution=merge-duplicates,return=minimal")

    def archive_items(self, keys: list[str], reason: str) -> None:
        """Copy to the archive first, delete from active second: a crash in between leaves the
        item in both tables (harmless, fixed by the next run), never in neither."""
        for i in range(0, len(keys), 100):
            chunk = keys[i:i + 100]
            in_list = "in.(" + ",".join(chunk) + ")"
            rows = self._rest("GET", "items_active", params={"select": "*", "portal_key": in_list}).json()
            self.insert_archive(rows, reason)
            self._rest("DELETE", "items_active", params={"portal_key": in_list})

    def known_keys(self) -> set[str]:
        keys = {r["portal_key"] for r in self.list_active()}
        offset = 0
        while True:
            rows = self._rest("GET", "items_archive", params={"select": "portal_key", "limit": 1000,
                                                              "offset": offset}).json()
            keys |= {r["portal_key"] for r in rows}
            if len(rows) < 1000:
                return keys
            offset += 1000

    def log_run(self, run: dict) -> None:
        self._rest("POST", "sync_runs", json=run, prefer="return=minimal")

    # --- images (private bucket)
    def put_image(self, path: str, data: bytes) -> None:
        r = self.http.post(f"{self.base}/storage/v1/object/{BUCKET}/{path}", content=data,
                           headers={"Content-Type": "image/jpeg", "x-upsert": "true"})
        r.raise_for_status()

    def get_image(self, path: str) -> bytes | None:
        r = self.http.get(f"{self.base}/storage/v1/object/{BUCKET}/{path}")
        return r.content if r.status_code == 200 else None


def today() -> date:
    return date.today()
