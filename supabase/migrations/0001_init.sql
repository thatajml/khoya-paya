-- Khoya-Paya: active items, archive, and sync run log.
-- Apply with the Supabase SQL editor, or `supabase db push`.
--
-- SECURITY MODEL: every table has row level security ON and NO policies, so the public
-- (anon / authenticated) API roles can read and write nothing. Only the service-role key,
-- which lives solely in GitHub Actions secrets, bypasses RLS. The Vercel app never talks to this DB.

create table if not exists items_active (
  portal_key      text primary key,                 -- sha256(image bytes | post | date)[:16]
  recovery_date   date        not null,
  rpf_post        text        not null,
  train_no        text        not null default '',
  train_name      text        not null default '',
  train_match     text        not null default '',  -- number | name | name_ambiguous | unmatched
  coach           text        not null default '',
  station         text        not null default '',
  category        text        not null,
  recovered_from  text        not null default '',  -- original sentence from the portal
  custodian       text        not null default '',
  custodian_contact text      not null default '',  -- private: never copied into the repo or the app
  sensitive       boolean     not null default false,   -- cash/jewellery/wallet: shown blurred in the app
  people_detected boolean     not null default false,   -- a face was found: photo stays private, never public
  image_path      text,                              -- object path in the private bucket "rpf-images"
  first_seen      date        not null,
  last_seen       date        not null,
  missing_runs    int         not null default 0     -- consecutive daily runs in which the portal did not list it
);
create index if not exists items_active_date_idx on items_active (recovery_date);

create table if not exists items_archive (
  like items_active including defaults,
  archived_at     timestamptz not null default now(),
  archive_reason  text        not null check (archive_reason in
                    ('removed_from_portal', 'retention_expired')),
  primary key (portal_key)
);
create index if not exists items_archive_archived_idx on items_archive (archived_at);

create table if not exists sync_runs (
  id            bigint generated always as identity primary key,
  started_at    timestamptz not null default now(),
  status        text        not null,               -- ok | aborted | failed
  window_from   date,
  window_to     date,
  fetched       int,
  new_items     int,
  archived      int,
  portal_newest date,                                -- newest recovery date on the portal (staleness signal)
  note          text
);

alter table items_active  enable row level security;
alter table items_archive enable row level security;
alter table sync_runs     enable row level security;
-- (intentionally no policies)

-- Private bucket for the cleaned (face-blurred, EXIF-free) photos.
insert into storage.buckets (id, name, public) values ('rpf-images', 'rpf-images', false)
on conflict (id) do nothing;
