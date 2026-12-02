"""EXP-188 receipts: content-hashed, write-once receipt files (Amendment 6 removed the divisor re-tune that used to live here).

Receipts are canonical JSON with a ``content_hash`` over the body. ``write_receipt`` publishes once and never
overwrites: an existing receipt is replayed read-only when its hash matches, otherwise refused. Synthetic model ids
(``SYNTHETIC_PREFIX``) are refused before any receipt is written (SYNTHETIC_IN_TUNING).
Receipts are capped at MAX_RECEIPT_BYTES (1 MiB); the stage summaries (SUMMARY_NAMES) are capped at the larger SUMMARY_MAX_BYTES (8 MiB).
"""
import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path

from experiments.size_pnl_shortvol import Refusal

ALPHA = 0.5
_CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"
MAX_RECEIPT_BYTES = 1 << 20
SUMMARY_MAX_BYTES = 8 << 20  # inner_summary.json / outer_summary.json carry per-period accounts for every arm and phi; the widened windows (ten periods) outgrow 1 MiB
SUMMARY_NAMES = ("inner_summary.json", "outer_summary.json")
SYNTHETIC_PREFIX = "synthetic-"


def _limit(path):
    """The byte bound of the receipt at ``path``: SUMMARY_MAX_BYTES for a stage summary, else MAX_RECEIPT_BYTES. Writer and reader share it."""
    return SUMMARY_MAX_BYTES if Path(path).name in SUMMARY_NAMES else MAX_RECEIPT_BYTES


def _refuse_synthetic(model_id):
    """Refuses a synthetic model id: synthetic predictors can never be tuned or receipted (SYNTHETIC_IN_TUNING)."""
    if str(model_id).startswith(SYNTHETIC_PREFIX):
        raise Refusal(_CONFLICT, "a synthetic model cannot be tuned or receipted as a tuning result",
                      {"reason": "SYNTHETIC_IN_TUNING"})


def _admit(body):
    """The JSON-decoded form of ``body``: what a receipt publishes and hashes. Non-dict or non-JSON input is refused."""
    if not isinstance(body, dict):
        raise ValueError(f"a receipt body must be a dict, got {type(body).__name__}")
    try:
        return json.loads(json.dumps(body, allow_nan=False))
    except (TypeError, ValueError) as exc:  # non-serialisable values, NaN/inf, mixed key types
        raise ValueError(f"a receipt body must be strict JSON: {exc}") from exc


def _digest(admitted):
    """sha256 of the canonical JSON of an admitted mapping; it must not carry ``content_hash``."""
    if "content_hash" in admitted:
        raise ValueError("a receipt body must not contain content_hash")
    text = json.dumps(admitted, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def receipt_hash(body):
    """sha256 of the canonical JSON of ``body`` after admission; the body itself must not carry ``content_hash``."""
    return _digest(_admit(body))


def _refuse(reason, path, message):
    return Refusal(_CONFLICT, message, {"reason": reason, "path": str(path)})


def _read_capped(path):
    """Bytes of the regular file at ``path``, opened without following a symlink and capped at ``_limit(path)``.

    O_NONBLOCK keeps a FIFO from blocking the open; the fstat check then refuses it.
    """
    limit = _limit(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{path} is not a regular file")
        if st.st_size > limit:
            raise ValueError(f"{path} is larger than {limit} bytes")
        parts, total = [], 0
        while total <= limit:  # reads at most limit + 1 bytes in all
            part = os.read(fd, limit + 1 - total)
            if not part:
                break
            parts.append(part)
            total += len(part)
        if total > limit:
            raise ValueError(f"{path} grew past {limit} bytes")
        return b"".join(parts)
    finally:
        os.close(fd)


def _fsync_dir(directory):
    """Flush a directory so a link created in it is durable."""
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _read(path):
    """The receipt at ``path`` with its content_hash checked against its body; refuses when unreadable."""
    try:
        data = json.loads(_read_capped(path).decode("utf-8"))
    except (OSError, ValueError) as exc:  # UnicodeDecodeError and JSONDecodeError are ValueErrors
        raise _refuse("tuning_receipt_unreadable", path, f"tuning receipt {path} is unreadable") from exc
    if not isinstance(data, dict) or "content_hash" not in data:
        raise _refuse("tuning_receipt_unreadable", path, f"tuning receipt {path} has no content_hash")
    body = {k: v for k, v in data.items() if k != "content_hash"}
    try:
        digest = receipt_hash(body)
    except (ValueError, TypeError) as exc:  # e.g. a hand-edited NaN or a non-dict body
        raise _refuse("tuning_receipt_unreadable", path, f"tuning receipt {path} is unreadable") from exc
    if digest != data["content_hash"]:
        raise _refuse("tuning_receipt_unreadable", path, f"tuning receipt {path} does not match its hash")
    return data


def _same_or_refuse(path, digest):
    """The existing receipt when it carries ``digest`` (read-only replay); otherwise a conflict."""
    data = _read(path)
    if data["content_hash"] != digest:
        raise _refuse("tuning_receipt_changed", path, f"tuning receipt {path} differs from the new body")
    return data


def write_receipt(path, body):
    """``body`` plus its content_hash, written once. An existing receipt is replayed read-only or refused, never overwritten."""
    _refuse_synthetic(body.get("model_id", "")) if isinstance(body, dict) else None
    path = Path(path)
    admitted = _admit(body)  # refused before any filesystem access
    digest = _digest(admitted)
    full = dict(admitted, content_hash=digest)
    text = json.dumps(full, sort_keys=True, indent=2) + "\n"
    limit = _limit(path)
    if len(text.encode("utf-8")) > limit:  # refused before any filesystem access, so load can always read it
        raise _refuse("tuning_receipt_too_large", path, f"tuning receipt {path} exceeds {limit} bytes")
    if path.exists():
        return _same_or_refuse(path, digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile("w", delete=False, dir=path.parent, encoding="utf-8", suffix=".tmp")
    try:
        with tmp:
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        try:
            os.link(tmp.name, path)  # atomic and fails if the target exists
        except FileExistsError:
            return _same_or_refuse(path, digest)
        _fsync_dir(path.parent)
        return full
    finally:
        os.unlink(tmp.name)


def load_receipt(path):
    """The verified receipt at ``path``; refuses when it is missing (the 2025 stage's start gate) or tampered."""
    if not Path(path).exists():
        raise _refuse("tuning_receipt_missing", path, f"tuning receipt {path} is missing")
    return _read(path)
