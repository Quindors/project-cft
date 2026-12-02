# monitor/dual_sink.py
"""Local-primary sink that mirrors event rows to Supabase.

Reads (categories, corrections, priors) come from the local sink only — it is
the source of truth. Writes go to both: the local write is synchronous and
authoritative; mirrored rows queue up and ship to Supabase on a background
thread so cloud latency or outages never stall the monitor loop.

All sink methods are called from the runner's single loop thread; only the
background flusher touches the Supabase sink, one flush at a time.

The mirror is looked up at each flush rather than fixed at boot: a project
connected from the dashboard starts receiving rows at the next flush, one
that is disconnected stops, and one that is swapped for another gets a new
connection (monitor/supa_mirror.generation). While nothing is connected this
is the local sink and nothing more.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, List


class DualSink:
    def __init__(self, primary, mirror=None, mirror_factory=None):
        """`mirror` is a ready cloud sink that is always on; `mirror_factory`
        builds one on demand and is consulted only while mirroring is
        enabled, which is what lets a project be connected at runtime."""
        self.primary = primary
        self.mirror = mirror
        self._mirror_factory = mirror_factory
        self._mirror_generation = None
        self._pending: List[Dict[str, Any]] = []
        self._flushing = threading.Lock()

    def _mirroring(self) -> bool:
        if self._mirror_factory is None:
            return self.mirror is not None
        from monitor import supa_mirror
        return supa_mirror.enabled()

    def _live_mirror(self):
        """The cloud sink to ship to right now, or None while mirroring is off."""
        if self._mirror_factory is None:
            return self.mirror
        from monitor import supa_mirror
        if not supa_mirror.enabled():
            self.mirror = None
            return None
        if self.mirror is None or self._mirror_generation != supa_mirror.generation():
            self._mirror_generation = supa_mirror.generation()
            self.mirror = self._mirror_factory()
        return self.mirror

    # ------------------- writes -------------------

    def ensure_day(self, day) -> None:
        self.primary.ensure_day(day)

    def enqueue_record(self, record: Dict[str, Any]) -> None:
        self.primary.enqueue_record(record)
        if self._mirroring():
            self._pending.append(record)
        elif self._pending:
            self._pending = []   # disconnected: what was queued stays local

    def flush_if_needed(self):
        result = self.primary.flush_if_needed()
        if self._pending and self._flushing.acquire(blocking=False):
            batch, self._pending = self._pending, []
            threading.Thread(
                target=self._mirror_flush, args=(batch,), daemon=True, name="mirror-flush"
            ).start()
        return result

    def _mirror_flush(self, batch: List[Dict[str, Any]]) -> None:
        # _flushing was acquired by flush_if_needed; release when done.
        from monitor import problems, status
        try:
            mirror = self._live_mirror()
            if mirror is None:
                return
            for record in batch:
                mirror.enqueue_record(record)
            mirror.flush(force=True)
            status.clear_problem("mirror")
        except Exception as e:
            print(f"[mirror] flush failed, {len(batch)} rows not mirrored (local data intact): {e}")
            status.report_problem("mirror", problems.Problem(
                "Your activity isn't reaching the cloud copy, so the hosted "
                "dashboard will show stale numbers whenever this PC is off.",
                f"Everything is safe in the local database. Supabase said: "
                f"{' '.join(str(e).split())[:160]}. Check SUPABASE_URL and "
                f"SUPABASE_KEY in the .env next to the app (or reconnect "
                f"from the dashboard's Supabase card) and this PC's "
                f"internet connection; it retries on the next flush."))
        finally:
            self._flushing.release()

    def close(self) -> None:
        # Final mirror flush is synchronous but bounded by the sink's own retries.
        with self._flushing:
            try:
                mirror = self._live_mirror()
                if mirror is not None:
                    for record in self._pending:
                        mirror.enqueue_record(record)
                    mirror.close()
                self._pending = []
            except Exception as e:
                print(f"[mirror] close failed: {e}")
        self.primary.close()

    # ------------------- reads (local is the source of truth) -------------------

    def get_categories(self) -> List[Dict]:
        return self.primary.get_categories()

    def load_corrections(self, days_back: int = 7) -> List[Dict]:
        return self.primary.load_corrections(days_back)

    def load_prior_classifications(self, days_back: int = 7, min_confidence: float = 0.85) -> List[Dict]:
        return self.primary.load_prior_classifications(days_back, min_confidence)
