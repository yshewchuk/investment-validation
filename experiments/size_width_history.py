"""EXP-189 #3472: a sweep's per-month histories, kept in the sweep's `size_width_spool.Spool` (anonymous scratch file) instead of in memory; only per-item tokens and dates stay resident. A scratch write or read failure is the Spool's refusal (RESOURCE_UNAVAILABLE, scratch_unavailable)."""
import pandas as pd

from engine.pnl_sim import WINDOW_MONTHS


def window_start(frame):
    """The decision cutoff (``pricing.decide`` -> ``engine.pnl_sim.trailing_cutoff``) reads only history dated in [month start - WINDOW_MONTHS, month start), so older frames cannot change this month's decisions. None when the frame has no rows (no cutoff to bound)."""
    if not len(frame):
        return None
    return pd.to_datetime(frame["event_date"]).min().to_period("M").start_time - pd.DateOffset(months=WINDOW_MONTHS)


class FrameLog:
    """Frames in append order, each spooled; resident are only (token, newest) per frame, newest the latest event date (None for a zero-row frame)."""
    def __init__(self, spool):
        self._spool, self._items = spool, []

    def append(self, frame):
        newest = pd.to_datetime(frame["event_date"]).max() if len(frame) else None
        self._items.append((self._spool.put(frame), newest))

    def __len__(self):
        return len(self._items)

    def __getitem__(self, i):
        return self._spool.get(self._items[i][0])

    def __iter__(self):
        for token, _newest in self._items:
            yield self._spool.get(token)

    def recent(self, since):
        """The re-read frames, in append order, that are zero-row (they can decide concat dtypes) or end on/after ``since``; all of them when ``since`` is None."""
        return [self._spool.get(token) for token, newest in self._items
                if since is None or newest is None or newest >= since]


class RecordLog:
    """An append-only list of dicts: each ``extend`` is one spooled item, so the dicts stay in scratch."""
    __hash__ = None

    def __init__(self, spool):
        self._spool, self._items, self._count = spool, [], 0

    def extend(self, rows):
        rows = list(rows)
        if rows:
            self._items.append(self._spool.put(rows))
            self._count += len(rows)

    def __iadd__(self, rows):
        self.extend(rows)
        return self

    def __iter__(self):
        for token in self._items:
            yield from self._spool.get(token)

    def __len__(self):
        return self._count

    def spooled(self): return len(self._items)  # the mark rows_from takes (one item per non-empty extend)

    def rows_from(self, mark): return [row for token in self._items[mark:] for row in self._spool.get(token)]

    def __eq__(self, other):
        return list(self) == other
