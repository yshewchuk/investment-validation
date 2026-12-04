"""EXP-189 #3467: per-quarter run state kept in an anonymous temporary file instead of in memory. The file is unlinked at creation
(tempfile.TemporaryFile, under TMPDIR), so nothing is left behind on success, failure or kill. A write or read failure refuses
RESOURCE_UNAVAILABLE (reason scratch_unavailable)."""
import os
import pickle
import tempfile

from engine.v2.ops.errors import fail


class Spool:
    # put(obj) -> token (the byte offset); get(token) -> a fresh unpickled copy; .bytes = bytes written so far
    def __init__(self):
        self._file, self.bytes = None, 0

    def put(self, obj):
        try:
            if self._file is None:
                self._file = tempfile.TemporaryFile(prefix="exp189-spool-")
            self._file.seek(0, os.SEEK_END)
            offset = self._file.tell()
            pickle.dump(obj, self._file, protocol=pickle.HIGHEST_PROTOCOL)
            self._file.flush()
            self.bytes = self._file.tell()
            return offset
        except OSError as exc:
            raise fail("RESOURCE_UNAVAILABLE", "scratch spool write failed", details={"reason": "scratch_unavailable"}) from exc

    def get(self, token):
        try:
            self._file.seek(token)
            return pickle.load(self._file)
        except (OSError, EOFError, pickle.UnpicklingError) as exc:
            raise fail("RESOURCE_UNAVAILABLE", "scratch spool read failed", details={"reason": "scratch_unavailable"}) from exc


class Months:
    """The (chunk, events, output) months of a stage, written once and re-read on every iteration: the chunk shared by a quarter's consecutive
    months is written once and is one object across them, and an iteration holds one quarter's chunk at a time."""
    def __init__(self, months):
        self._spool, self._items, last, chunk_token = Spool(), [], None, None
        for chunk, events, output in months:
            if chunk is not last:
                chunk_token, last = self._spool.put(chunk), chunk
            self._items.append((chunk_token, self._spool.put(events), output))

    def __len__(self):
        return len(self._items)

    @property
    def bytes(self):
        return self._spool.bytes

    def __iter__(self):
        token, chunk = None, None  # the token of the chunk held here, per iteration, so interleaved iterations stay correct
        for chunk_token, events_token, output in self._items:
            if chunk_token != token:
                chunk = None  # drop the previous quarter before its successor is loaded
                chunk, token = self._spool.get(chunk_token), chunk_token
            yield chunk, self._spool.get(events_token), output
