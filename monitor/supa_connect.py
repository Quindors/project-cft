# monitor/supa_connect.py
"""Bring your own Supabase: check a project, connect it, say what is wrong.

cft keeps everything in the local database. A Supabase project is an optional
mirror, there so the hosted dashboard and the phone app have something to
read while this PC is off. It is the user's own project: they make it, they
run supabase/schema.sql in it once, and they paste its URL and anon key into
the dashboard's "Connect Supabase" card, which lands here.

Nothing is saved until the project has been looked at with the key given and
found to carry what cft writes to. The looking is read-only: one select per
table naming every column the mirror sends, asking for zero rows (so the
project checks the names and reads nothing, however much history is in it),
and one call of the phone's summary function. Each way that can fail is told
apart, because each has a different fix:

    unreachable  nothing answers at that address      -> check the Project URL
    bad_key      the project refuses the key          -> copy the anon key again
    secret_key   it is the service_role / secret key  -> use the anon key instead
    empty        the project has none of cft's tables -> run schema.sql in it
    behind       an older cft set it up               -> run schema.sql again

schema.sql is safe to run again on anything, which is why "behind" needs no
list of migrations: one file, run once more, is always the answer.
"""
from __future__ import annotations

import base64
import json
import os
import re
import sqlite3
import threading
import time
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

from monitor import problems, supa_mirror
from monitor.paths import data_dir, resource_path

# Every column cft sends to or reads from each table. A project passes when
# all of these can be selected with the key given.
EXPECTED: Dict[str, Tuple[str, ...]] = {
    "focus_logs": ("id", "timestamp", "current_window", "category_name", "confidence",
                   "reason", "human_label", "events", "intention_id", "align_score",
                   "human_align"),
    "categories": ("id", "name", "description", "is_productive"),
    "intentions": supa_mirror._INTENTION_COLS,
    "projects": supa_mirror._PROJECT_COLS,
    "sessions_v": ("id", "text", "started_at", "ended_at", "status", "llm_category",
                   "project_id", "project_name", "avg_align", "top_category",
                   "top_share", "paused_sec", "outcome"),
}
_SUMMARY_FN = "mobile_summary"

_ENV = ("SUPABASE_URL", "SUPABASE_KEY", "MIRROR_SUPABASE")

_WHERE_VALUES = ("Both are in your Supabase project under Project Settings: the "
                 "Project URL (it looks like https://abcdefghijklmnop.supabase.co) "
                 "on the Data API page, and the anon key (newer projects call it "
                 "the publishable key) on the API Keys page.")
_RUN_SCHEMA = ("In your Supabase project open SQL Editor, start a new query, paste "
               "all of supabase/schema.sql (the card's Copy setup SQL button puts it "
               "on your clipboard) and press Run.")


class Finding(problems.Problem):
    """A Problem that also says which kind it is (`reason`) and, for a project
    that is behind, what it lacks (`missing`)."""

    reason: str
    missing: Tuple[str, ...]

    def __new__(cls, reason: str, message: str, fix: str, missing=()) -> "Finding":
        self = super().__new__(cls, message, fix)
        self.reason = reason
        self.missing = tuple(missing)
        return self

    def as_status(self) -> Dict:
        return {"message": self.message, "fix": self.fix, "reason": self.reason,
                "missing": list(self.missing)}


# ------------------------------ the two values ------------------------------

def clean_url(raw) -> str:
    """The project's base address from whatever was pasted: a bare host gets
    https://, and a copied API address (…/rest/v1/) loses its path."""
    url = str(raw or "").strip().strip("\"'")
    if not url:
        return ""
    if "://" not in url:
        url = "https://" + url
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.netloc:
        return ""
    return f"{u.scheme}://{u.netloc}"


def host_of(url: str) -> str:
    return urlparse(url or "").netloc


def _is_secret_key(key: str) -> bool:
    """True for a key that bypasses row level security: the new sb_secret_…
    kind, or a legacy JWT whose role claim is service_role. Read from the key
    itself, so it is caught before the key is sent anywhere."""
    if key.startswith("sb_secret_"):
        return True
    parts = key.split(".")
    if len(parts) != 3:
        return False
    try:
        payload = parts[1] + "=" * (-len(parts[1]) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload.encode("ascii")))
    except (ValueError, UnicodeError):
        return False
    return isinstance(claims, dict) and claims.get("role") == "service_role"


# --------------------------------- checking ---------------------------------

_TIMED_OUT = "57014"   # Postgres: canceling statement due to statement timeout
_MISSING_COLUMN = re.compile(r"column (?:\w+\.)?\"?(\w+)\"? does not exist")


def _client(url: str, key: str):
    from supabase import create_client
    try:
        from supabase.lib.client_options import SyncClientOptions as Options
    except ImportError:  # older supabase-py
        from supabase.lib.client_options import ClientOptions as Options
    return create_client(url, key, options=Options(postgrest_client_timeout=10))


def _err_code(e: Exception) -> str:
    return str(getattr(e, "code", "") or "")


def _err_text(e: Exception) -> str:
    return " ".join(f"{getattr(e, 'message', '') or ''} {getattr(e, 'details', '') or ''} {e}".split())


def _is_api_error(e: Exception) -> bool:
    """An answer from the project (as opposed to no answer at all)."""
    return type(e).__name__ == "APIError"


def _refuses_key(e: Exception) -> bool:
    text = _err_text(e).lower()
    return _err_code(e) in ("401", "403", "PGRST301", "PGRST302") or "invalid api key" in text \
        or "no api key" in text or "jwt" in text


def _missing_from(sb, table: str, cols: Tuple[str, ...]) -> List[str]:
    """What `table` lacks: [] when every column answers, [table] when the
    table itself is not there, else ["table.column", ...]. Raises anything
    that is not about a missing table or column.

    Zero rows are asked for: the names get checked and nothing is read. A
    one-row select of sessions_v on a project with a year of history and no
    index ran into the anon role's three-second limit (seen on a real
    project, 2026-12-02), which says nothing about whether the view exists.
    """
    want = list(cols)
    missing: List[str] = []
    while want:
        try:
            sb.table(table).select(",".join(want)).limit(0).execute()
            return missing
        except Exception as e:
            code, text = _err_code(e), _err_text(e)
            if code in ("PGRST205", "42P01"):
                return [table]
            if code == _TIMED_OUT:
                return missing   # it ran long enough to time out: it is there
            m = _MISSING_COLUMN.search(text) if code in ("42703", "PGRST204") else None
            if m and m.group(1) in want:
                want.remove(m.group(1))
                missing.append(f"{table}.{m.group(1)}")
                continue
            raise
    return missing or [table]


def check(url: str, key: str) -> Optional[Finding]:
    """Look at the project with the key given. None when cft can mirror to it
    as it stands; otherwise the one thing to fix, in two sentences."""
    host = host_of(url)
    if _is_secret_key(key):
        return Finding(
            "secret_key",
            "That is the project's secret service_role key, which can read, "
            "change and delete everything in it.",
            "cft only needs the anon key (newer projects call it the publishable "
            "key), which is limited to what the setup SQL allows. Copy that one "
            "from Project Settings, API Keys, and keep the secret key to yourself.")
    try:
        sb = _client(url, key)
    except Exception:
        return Finding(
            "unreachable",
            f"“{url}” doesn't look like a Supabase project address.",
            "Copy the Project URL again — it is in your Supabase project under "
            "Project Settings, Data API, and looks like "
            "https://abcdefghijklmnop.supabase.co.")

    missing: List[str] = []
    try:
        for table, cols in EXPECTED.items():
            missing += _missing_from(sb, table, cols)
        try:
            sb.rpc(_SUMMARY_FN, {"tz": "UTC"}).execute()
        except Exception as e:
            if _err_code(e) in ("PGRST202", "42883"):
                missing.append(f"{_SUMMARY_FN}()")
            elif not _is_api_error(e) or _refuses_key(e):
                raise
            # Anything else (a slow first run hitting the project's time limit,
            # say) means the function is there, which is all this asks.
    except Exception as e:
        if not _is_api_error(e):
            return Finding(
                "unreachable",
                f"cft couldn't reach {host or 'that address'}.",
                "Check the Project URL — in your Supabase project it is under "
                "Project Settings, Data API, and looks like "
                "https://abcdefghijklmnop.supabase.co — and that this PC is "
                "online. A project that has been paused for inactivity has to be "
                "restored on supabase.com first.")
        if _refuses_key(e):
            return Finding(
                "bad_key",
                f"{host} didn't accept that key.",
                "Copy the anon key again (newer projects call it the publishable "
                "key) from Project Settings, API Keys, in the same project the URL "
                "came from. It is one long string with no spaces.")
        print(f"[supabase] check failed: {_err_text(e)[:300]}")
        return Finding(
            "other",
            f"{host} answered, but not in a way cft understands.",
            f"{_RUN_SCHEMA} If it still fails after that, the project's own "
            f"words are in cft.log next to the app.")

    if not missing:
        return None
    tables = [t for t in EXPECTED if t != "sessions_v"]
    if all(t in missing for t in tables):
        return Finding(
            "empty",
            f"{host} is reachable and the key works, but the project doesn't "
            f"have cft's tables yet.",
            f"{_RUN_SCHEMA} Then press Connect again.",
            missing)
    return Finding(
        "behind",
        f"{host} was set up by an older cft and is missing {_spoken(missing)}.",
        "Run supabase/schema.sql again in the project's SQL Editor (Copy setup "
        "SQL puts it on your clipboard). It is safe to run on a project that "
        "is already in use: it adds what is missing and leaves your rows alone.",
        missing)


def _spoken(missing: List[str]) -> str:
    """["intentions.paused_sec", "sessions_v"] as words for a sentence."""
    names = [m.split(".", 1)[1] if "." in m else m for m in missing]
    names = list(dict.fromkeys(names))
    if len(names) > 6:
        names = names[:6] + [f"{len(names) - 6} more"]
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


# ---------------------------------- health ----------------------------------

_RECHECK_SEC = 15 * 60
_health_lock = threading.Lock()
_health: Dict = {"for": None, "at": 0.0, "finding": None, "checking": False}


def _current() -> Tuple[str, str]:
    return (os.getenv("SUPABASE_URL", "").strip(), os.getenv("SUPABASE_KEY", "").strip())


def _remember(pair: Tuple[str, str], finding: Optional[Finding]) -> None:
    with _health_lock:
        _health.update({"for": pair, "at": time.time(), "finding": finding, "checking": False})


def check_now() -> Optional[Finding]:
    """Check the connected project right now and remember the answer."""
    pair = _current()
    if not all(pair):
        return None
    finding = check(*pair)
    _remember(pair, finding)
    return finding


def _check_in_background() -> None:
    pair = _current()
    with _health_lock:
        fresh = _health["for"] == pair and time.time() - _health["at"] < _RECHECK_SEC
        if fresh or _health["checking"]:
            return
        _health["checking"] = True

    def worker():
        try:
            _remember(pair, check(*pair))
        except Exception as e:  # never let a status poll take the API down
            print(f"[supabase] background check failed: {e!r}")
            with _health_lock:
                _health["checking"] = False

    threading.Thread(target=worker, daemon=True, name="supabase-check").start()


def status() -> Dict:
    """What the card needs: whether a project is connected, which one (never
    the key), whether rows are being mirrored, and the one problem if any."""
    url, key = _current()
    configured = bool(url and key)
    out = {"configured": configured, "host": host_of(url) if configured else "",
           "mirroring": supa_mirror.enabled(), "checked": False, "problem": None}
    if not configured:
        return out
    _check_in_background()
    with _health_lock:
        if _health["for"] == (url, key):
            out["checked"] = True
            if _health["finding"] is not None:
                out["problem"] = _health["finding"].as_status()
    return out


# ----------------------------- connect / disconnect -----------------------------

def _local_categories() -> List[Dict]:
    path = data_dir() / "focus.db"
    if not path.exists():
        return []
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT name, description, is_productive FROM categories").fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()
    return [{"name": n, "description": d or "", "is_productive": None if p is None else bool(p)}
            for (n, d, p) in rows if n]


def connect(url, key) -> Optional[Finding]:
    """Check the project and, only if it passes, save the settings and start
    mirroring: from the next row on, with no restart. Returns the problem, or
    None when connected."""
    from monitor.creds import _persist_env_var

    url, key = clean_url(url), "".join(str(key or "").split())
    if not url or not key:
        return Finding(
            "incomplete",
            "Connecting needs two things from your Supabase project: its URL "
            "and its anon key.",
            _WHERE_VALUES)
    finding = check(url, key)
    if finding is not None:
        return finding

    for name, value in zip(_ENV, (url, key, "1")):
        os.environ[name] = value
        _persist_env_var(name, value)
    supa_mirror.reset()
    _remember((url, key), None)

    # What this PC already knows that the readers need: the categories, the
    # projects and every session. Activity rows are mirrored from here on;
    # the ones logged before stay local.
    try:
        from monitor import intentions, projects
        supa_mirror.mirror_categories(_local_categories())
        projects.mirror_all()
        intentions.mirror_all()
    except Exception as e:
        print(f"[supabase] first copy skipped ({e!r}); it runs again at the next start")
    print(f"[supabase] connected to {host_of(url)}; mirroring is on")
    return None


def disconnect() -> None:
    """Forget the project. The values are blanked, not deleted, so the .env
    still shows which settings exist. Nothing in the project is touched."""
    from monitor.creds import _persist_env_var

    for name in _ENV:
        os.environ.pop(name, None)
        _persist_env_var(name, "")
    supa_mirror.reset()
    with _health_lock:
        _health.update({"for": None, "at": 0.0, "finding": None, "checking": False})
    print("[supabase] disconnected; this PC's data stays local")


def schema_sql() -> Optional[str]:
    """supabase/schema.sql as shipped with this build, for the card's copy
    button; None if the build somehow lacks it."""
    try:
        return resource_path("supabase", "schema.sql").read_text(encoding="utf-8")
    except OSError:
        return None
