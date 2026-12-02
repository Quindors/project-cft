-- cft: the whole cloud schema, in one file.
--
-- HOW TO USE
--   1. Make a Supabase project of your own (supabase.com, the free tier is
--      plenty).
--   2. In it, open SQL Editor -> New query, paste this whole file, press Run.
--   3. In cft's dashboard, open "Connect Supabase" and paste the project URL
--      and the anon (publishable) key from Project Settings -> API.
--
-- Safe to run again at any time, on an empty project or on one an older cft
-- set up: every statement either creates what is missing or replaces what is
-- there, and no row of yours is touched. When a newer cft says the cloud copy
-- is behind, running this file again is the whole fix.
--
-- WHAT THIS IS FOR
--   cft keeps everything in a local database on your PC; that is the source of
--   truth. This project is an optional mirror of it, so the hosted dashboard
--   and the phone app have something to read while the PC is off. Nothing
--   here is required to use cft.
--
-- WHO CAN DO WHAT
--   cft, the dashboard and the phone all use the project's anon key, so the
--   policies below are written for that key: it may read everything, add
--   rows, and change only what the app needs to change. It can not rewrite
--   history (timestamps, window titles), empty a table, or delete activity
--   rows. Anyone holding your anon key can read your data: treat the key and
--   the project URL as private.
--
-- One line below removes data, and only from a project that an old cft
-- (before 2026-11-18) wrote to: the typed_text column, which held keystrokes
-- that cft no longer records. See "Retired" near the end.

begin;

-- ---------------------------------------------------------------------------
-- Tables
-- ---------------------------------------------------------------------------

-- The categories activity is sorted into. is_productive: true counts toward
-- focus time, false counts against it, NULL is neutral (neither).
create table if not exists public.categories (
  id            serial primary key,
  name          text not null unique,
  description   text not null default '',
  is_productive boolean
);

-- One row per decision the monitor makes (about every ten seconds while you
-- are at the PC). "timestamp" holds the PC's local wall-clock time, stored as
-- if it were UTC: every reader strips the offset instead of converting.
create table if not exists public.focus_logs (
  id             serial primary key,
  "timestamp"    timestamptz not null,
  current_window text,
  category_name  text,
  confidence     real,
  reason         text,
  human_label    text,     -- your correction; wins over category_name
  events         jsonb,    -- the other window titles seen in the same interval
  intention_id   integer,  -- the focus session this row belongs to, if any
  align_score    real,     -- 0..1, how well the row fits that session's intention
  human_align    integer   -- your ruling on that: 1 on-intent, 0 off, NULL none
);

-- Focus sessions ("intentions"). The id is the monitor's own; times are the
-- PC's local "YYYY-MM-DD HH:MM:SS" strings, kept as text on purpose.
create table if not exists public.intentions (
  id           integer primary key,
  text         text not null,
  started_at   text not null,
  ends_at      text not null,
  ended_at     text,
  status       text not null,   -- active | held | completed | expired | ...
  llm_category text,
  project_id   integer,
  paused_sec   integer not null default 0,
  held_at      text,
  outcome      text             -- complete | incomplete | skipped, NULL unanswered
);

-- The long-lived things sessions are part of.
create table if not exists public.projects (
  id          integer primary key,
  name        text not null,
  description text not null default '',
  category    text,
  status      text not null default 'active',
  created_at  text not null,
  archived_at text
);

-- Columns added since the first version. A fresh project already has them
-- from the statements above; a project set up by an older cft gets them here.
alter table public.focus_logs add column if not exists intention_id integer;
alter table public.focus_logs add column if not exists align_score  real;
alter table public.focus_logs add column if not exists human_align  integer;
alter table public.intentions add column if not exists project_id integer;
alter table public.intentions add column if not exists paused_sec integer not null default 0;
alter table public.intentions add column if not exists held_at    text;
alter table public.intentions add column if not exists outcome    text;

-- ---------------------------------------------------------------------------
-- Indexes
-- ---------------------------------------------------------------------------

-- "The last N days" and "the newest row": what every reader asks first.
create index if not exists idx_focus_logs_timestamp
  on public.focus_logs ("timestamp");
-- A session's rows, for sessions_v below.
create index if not exists idx_focus_logs_intention
  on public.focus_logs (intention_id) where intention_id is not null;
-- Corrections, and the confident rows that prime the classifier's cache.
create index if not exists idx_focus_logs_human_label
  on public.focus_logs (human_label) where human_label is not null;
create index if not exists idx_focus_logs_confidence
  on public.focus_logs (confidence) where confidence >= 0.85;

-- ---------------------------------------------------------------------------
-- Access: row level security, policies, grants
-- ---------------------------------------------------------------------------

alter table public.focus_logs enable row level security;
alter table public.categories enable row level security;
alter table public.intentions enable row level security;
alter table public.projects   enable row level security;

-- Stated outright rather than left to the project's defaults, which differ
-- between older and newer Supabase projects.
grant usage on schema public to anon, authenticated, service_role;
grant all on table public.focus_logs, public.categories, public.intentions, public.projects
  to service_role;
grant usage, select on sequence public.focus_logs_id_seq, public.categories_id_seq
  to anon, authenticated, service_role;

-- focus_logs: read and add freely; change only the three columns a review
-- touches; delete only the monitor's own error placeholders.
drop policy if exists focus_logs_select on public.focus_logs;
drop policy if exists focus_logs_insert on public.focus_logs;
drop policy if exists focus_logs_update on public.focus_logs;
drop policy if exists focus_logs_delete on public.focus_logs;
create policy focus_logs_select on public.focus_logs for select to anon, authenticated using (true);
create policy focus_logs_insert on public.focus_logs for insert to anon, authenticated with check (true);
create policy focus_logs_update on public.focus_logs for update to anon, authenticated using (true) with check (true);
create policy focus_logs_delete on public.focus_logs for delete to anon, authenticated
  using (category_name in ('[ERROR]', '[PARSE_ERROR]'));
grant select, insert, delete on table public.focus_logs to anon, authenticated;
revoke update, truncate on table public.focus_logs from anon, authenticated;
grant update (human_label, category_name, human_align) on public.focus_logs to anon, authenticated;

-- categories: the dashboard manages them outright.
drop policy if exists categories_select on public.categories;
drop policy if exists categories_insert on public.categories;
drop policy if exists categories_update on public.categories;
drop policy if exists categories_delete on public.categories;
create policy categories_select on public.categories for select to anon, authenticated using (true);
create policy categories_insert on public.categories for insert to anon, authenticated with check (true);
create policy categories_update on public.categories for update to anon, authenticated using (true) with check (true);
create policy categories_delete on public.categories for delete to anon, authenticated using (true);
grant select, insert, update, delete on table public.categories to anon, authenticated;
revoke truncate on table public.categories from anon, authenticated;

-- intentions: the monitor upserts every change; a session is history, so
-- nothing deletes one.
drop policy if exists intentions_select on public.intentions;
drop policy if exists intentions_insert on public.intentions;
drop policy if exists intentions_update on public.intentions;
create policy intentions_select on public.intentions for select to anon, authenticated using (true);
create policy intentions_insert on public.intentions for insert to anon, authenticated with check (true);
create policy intentions_update on public.intentions for update to anon, authenticated using (true) with check (true);
grant select, insert, update on table public.intentions to anon, authenticated;
revoke delete, truncate on table public.intentions from anon, authenticated;

-- projects: a project is a label, not history, so the monitor may delete one
-- (it unlinks the sessions first).
drop policy if exists projects_select on public.projects;
drop policy if exists projects_insert on public.projects;
drop policy if exists projects_update on public.projects;
drop policy if exists projects_delete on public.projects;
create policy projects_select on public.projects for select to anon, authenticated using (true);
create policy projects_insert on public.projects for insert to anon, authenticated with check (true);
create policy projects_update on public.projects for update to anon, authenticated using (true) with check (true);
create policy projects_delete on public.projects for delete to anon, authenticated using (true);
grant select, insert, update, delete on table public.projects to anon, authenticated;
revoke truncate on table public.projects from anon, authenticated;

-- ---------------------------------------------------------------------------
-- sessions_v: finished sessions, in the shape of the monitor's /api/sessions
-- ---------------------------------------------------------------------------
-- The hosted dashboard draws its forest from this while the PC is off. Mean
-- alignment honours your rulings (human_align wins over align_score); the top
-- category is the most-logged one after corrections, never Ambiguous, System
-- or an error placeholder. Dropped and rebuilt because its columns have
-- changed between versions, which "create or replace" does not allow.
drop view if exists public.sessions_v;
create view public.sessions_v
with (security_invoker = true) as
select i.id, i.text, i.started_at, i.ended_at, i.status, i.llm_category,
       i.project_id,
       p.name as project_name,
       (select avg(coalesce(case f.human_align when 1 then 1.0 when 0 then 0.0 end,
                            f.align_score))
          from public.focus_logs f where f.intention_id = i.id) as avg_align,
       t.cat   as top_category,
       t.share as top_share,
       i.paused_sec,
       i.outcome
from public.intentions i
left join public.projects p on p.id = i.project_id
left join lateral (
  select cat, round((n::numeric / sum(n) over ()), 3)::float8 as share
  from (
    select coalesce(nullif(trim(f.human_label), ''), f.category_name) as cat, count(*) as n
    from public.focus_logs f
    where f.intention_id = i.id
    group by 1
  ) s
  where cat is not null
    and lower(cat) not in ('ambiguous', 'system', '[error]', '[parse_error]')
  order by n desc
  limit 1
) t on true
where i.status in ('completed', 'expired');

grant select on public.sessions_v to anon, authenticated, service_role;

-- ---------------------------------------------------------------------------
-- mobile_summary(tz): everything the phone app shows, in one round trip
-- ---------------------------------------------------------------------------
-- tz is the phone's own timezone name (the app always passes it). Row
-- timestamps are local wall-clock time stored as UTC, so they are compared
-- against "now" in that timezone with the offset stripped. A session counts
-- as live only while the monitor is reporting (a row in the last 90 seconds)
-- and the session's own end is still ahead, so a PC that lost power can not
-- leave the phone locked. Runs with the caller's rights: the policies above
-- apply. Both lookups (today's rows, the newest row) are written so that
-- idx_focus_logs_timestamp answers them: the anon role gets three seconds per
-- request, and reading a year of history to count one day does not fit.
create or replace function public.mobile_summary(tz text default 'UTC')
returns jsonb
language sql
stable
set search_path = public
as $$
  with nowl as (
    select (now() at time zone tz) as now_local
  ),
  today as (
    select coalesce(nullif(trim(human_label), ''), category_name) as category_name
    from focus_logs, nowl
    where timestamp >= (date_trunc('day', nowl.now_local) at time zone 'UTC')
  ),
  cats as (
    select category_name, count(*)::int as samples
    from today
    where category_name is not null
    group by category_name
  ),
  latest as (
    select (timestamp at time zone 'UTC') as wall,
           coalesce(nullif(trim(human_label), ''), category_name) as category_name,
           align_score
    from focus_logs
    order by timestamp desc
    limit 1
  ),
  online as (
    select coalesce(
      (select latest.wall > nowl.now_local - interval '90 seconds' from latest, nowl),
      false
    ) as is_online
  ),
  live_session as (
    select exists (
      select 1
      from intentions, nowl
      where intentions.status = 'active'
        and intentions.ends_at is not null
        and intentions.ends_at > to_char(nowl.now_local, 'YYYY-MM-DD HH24:MI:SS')
    ) as is_live
  )
  select jsonb_build_object(
    'today_samples', (select count(*)::int from today),
    'categories', (select coalesce(jsonb_agg(jsonb_build_object('name', category_name, 'samples', samples) order by samples desc, category_name), '[]'::jsonb) from cats),
    'last_seen', (select wall from latest),
    'last_category', (select category_name from latest),
    'monitor_online', (select is_online from online),
    'session_active', (select is_online from online) and (select is_live from live_session),
    'align_score', (select align_score from latest)
  );
$$;

grant execute on function public.mobile_summary(text) to anon, authenticated, service_role;

-- ---------------------------------------------------------------------------
-- Retired: only does anything on a project an older cft set up
-- ---------------------------------------------------------------------------

-- Before 2026-11-18 cft recorded what was typed between decisions. It no
-- longer does, nothing ever read the column, and this removes it together
-- with everything in it.
alter table public.focus_logs drop column if exists typed_text;

-- An early index on the row's date in one fixed timezone; nothing asks for
-- it, and idx_focus_logs_timestamp covers what it was for.
drop index if exists public.idx_focus_logs_date;

commit;

-- Tell the API layer about the new tables now rather than at its next reload.
notify pgrst, 'reload schema';
