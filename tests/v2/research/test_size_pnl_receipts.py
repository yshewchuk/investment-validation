"""EXP-188 receipts: content-hashed, write-once receipt files. Synthetic bodies only; no repository.

The divisor re-tune (choose_c, tune, C_GRID) was removed by Amendment 6, so only the receipt library is tested here.
"""
import hashlib
import json
import math
import os
from pathlib import Path

import pytest

from experiments import size_pnl_receipts as receipts
from experiments import size_pnl_shortvol as sv

BODY = {"stage": "tuning", "model_id": "M", "c": 1.1}
CONFLICT = "EXPERIMENT_IDENTITY_CONFLICT"
UNREADABLE = "tuning_receipt_unreadable"


def test_receipt_hash_refuses_a_body_carrying_content_hash():
    with pytest.raises(ValueError):
        receipts.receipt_hash({"content_hash": "x"})


def test_receipt_hash_is_sha256_of_the_canonical_json():
    # The canonical text of {"a": 1} is the bytes '{"a":1}'; the digest is taken over those bytes directly.
    assert receipts.receipt_hash({"a": 1}) == hashlib.sha256(b'{"a":1}').hexdigest()


def test_write_refuses_a_non_dict_body_and_creates_no_file(tmp_path):
    path = tmp_path / "r.json"
    with pytest.raises(ValueError):
        receipts.write_receipt(path, [])
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_nested_int_keys_are_admitted_and_round_trip(tmp_path):
    # JSON stringifies the keys, so 2 and 10 sort as "10" < "2" unless the body is admitted first.
    path = tmp_path / "r.json"
    body = {"t": {2: 1, 10: 2}}
    written = receipts.write_receipt(path, body)
    assert written["t"] == {"2": 1, "10": 2}
    assert {k: v for k, v in written.items() if k != "content_hash"} == {"t": {"2": 1, "10": 2}}
    assert receipts.load_receipt(path) == written


def test_nan_body_is_refused_as_value_error(tmp_path):
    path = tmp_path / "r.json"
    with pytest.raises(ValueError):
        receipts.write_receipt(path, {"c": math.nan})
    assert not path.exists()


def test_write_then_load_round_trip(tmp_path):
    path = tmp_path / "sub" / "receipt.json"
    written = receipts.write_receipt(path, dict(BODY))
    assert written["content_hash"] == receipts.receipt_hash(BODY)
    assert {k: v for k, v in written.items() if k != "content_hash"} == BODY
    assert receipts.load_receipt(path) == written


def test_synthetic_model_id_is_refused_before_any_file_is_written(tmp_path):
    path = tmp_path / "r.json"
    with pytest.raises(sv.Refusal) as caught:
        receipts.write_receipt(path, {**BODY, "model_id": receipts.SYNTHETIC_PREFIX + "abc"})
    assert caught.value.code == CONFLICT
    assert caught.value.details == {"reason": "SYNTHETIC_IN_TUNING"}
    assert list(tmp_path.iterdir()) == []


def test_replay_with_the_same_body_leaves_the_file_untouched(tmp_path):
    path = tmp_path / "r.json"
    first = receipts.write_receipt(path, dict(BODY))
    before = path.stat()
    again = receipts.write_receipt(path, dict(BODY))
    after = path.stat()
    assert again == first
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_changed_body_refuses_and_leaves_the_file_alone(tmp_path):
    path = tmp_path / "r.json"
    receipts.write_receipt(path, dict(BODY))
    original = path.read_bytes()
    with pytest.raises(sv.Refusal) as caught:
        receipts.write_receipt(path, {**BODY, "c": 0.9})
    assert caught.value.code == CONFLICT
    assert caught.value.details == {"reason": "tuning_receipt_changed", "path": str(path)}
    assert path.read_bytes() == original


def test_corrupt_file_refuses_and_is_never_repaired(tmp_path):
    path = tmp_path / "r.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(sv.Refusal) as caught:
        receipts.write_receipt(path, dict(BODY))
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == UNREADABLE
    assert path.read_text(encoding="utf-8") == "{not json"


def test_no_temp_files_are_left_behind(tmp_path):
    path = tmp_path / "r.json"
    receipts.write_receipt(path, dict(BODY))
    receipts.write_receipt(path, dict(BODY))
    with pytest.raises(sv.Refusal):
        receipts.write_receipt(path, {**BODY, "c": 0.9})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["r.json"]


def test_lost_link_race_rereads_the_winner(tmp_path, monkeypatch):
    seed = tmp_path / "seed.json"
    winner = receipts.write_receipt(seed, dict(BODY))
    path = tmp_path / "r.json"

    def race(src, dst):  # a concurrent writer lands the same receipt just before our link
        Path(dst).write_text(seed.read_text(encoding="utf-8"), encoding="utf-8")
        raise FileExistsError(dst)

    monkeypatch.setattr(receipts.os, "link", race)
    assert receipts.write_receipt(path, dict(BODY)) == winner


def test_load_missing_receipt_refuses(tmp_path):
    with pytest.raises(sv.Refusal) as caught:
        receipts.load_receipt(tmp_path / "nope.json")
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == "tuning_receipt_missing"


def test_load_tampered_receipt_refuses(tmp_path):
    path = tmp_path / "r.json"
    receipts.write_receipt(path, dict(BODY))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["c"] = 0.9  # body changed, content_hash left as written
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(sv.Refusal) as caught:
        receipts.load_receipt(path)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == UNREADABLE


def test_oversize_receipt_is_refused_at_write_and_unreadable_at_load(tmp_path):
    big = {**BODY, "pad": "x" * receipts.MAX_RECEIPT_BYTES}
    path = tmp_path / "big.json"
    # The writer refuses an oversize body before touching the filesystem: no target, no temp file.
    with pytest.raises(sv.Refusal) as caught:
        receipts.write_receipt(path, big)
    assert caught.value.code == CONFLICT
    assert caught.value.details == {"reason": "tuning_receipt_too_large", "path": str(path)}
    assert list(tmp_path.iterdir()) == []
    # A well-formed, correctly hashed oversize receipt written by hand: the size cap alone must refuse it on load.
    full = dict(big, content_hash=receipts.receipt_hash(big))
    path.write_bytes((json.dumps(full, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    assert path.stat().st_size > receipts.MAX_RECEIPT_BYTES
    with pytest.raises(sv.Refusal) as caught:
        receipts.load_receipt(path)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == UNREADABLE


def test_symlinked_receipt_refuses_as_unreadable(tmp_path):
    seed = tmp_path / "seed.json"
    receipts.write_receipt(seed, dict(BODY))
    link = tmp_path / "link.json"
    os.symlink(seed, link)
    with pytest.raises(sv.Refusal) as caught:
        receipts.load_receipt(link)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == UNREADABLE


def test_missing_hash_refuses_as_unreadable(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps(dict(BODY)), encoding="utf-8")
    with pytest.raises(sv.Refusal) as caught:
        receipts.load_receipt(path)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == UNREADABLE


def test_nan_receipt_text_refuses_as_unreadable(tmp_path):
    path = tmp_path / "r.json"
    path.write_text('{"a": NaN, "content_hash": "x"}', encoding="utf-8")
    with pytest.raises(sv.Refusal) as caught:
        receipts.load_receipt(path)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == UNREADABLE


@pytest.mark.parametrize("text", ["[1, 2]", '"text"', "7"])
def test_non_dict_json_refuses_as_unreadable(tmp_path, text):
    path = tmp_path / "r.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(sv.Refusal) as caught:
        receipts.load_receipt(path)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == UNREADABLE


ACCOUNT6 = ("wanted", "funded", "final_equity", "total_return", "max_drawdown", "peak_open")
VIEWS6 = ("F", "mid", "harsh", "unknown0", "unknown1", "midfloor")
STRUCTS = tuple(f"s{j}" for j in range(7))
REASONS = ("no_signal", "short_history", "missing_price", "cap_binding", "other")
DEBITS = ("0.00", "0.25", "0.50", "0.75", "1.00")
PHIS = (0.5, 0.7, 0.9)


def _summary_body(periods=10, labels=6, phis=3):
    """A synthetic inner-summary-shaped body at the worst-case size of the 2016-2025 windows (distinct floats)."""
    counter = [0]

    def num():
        counter[0] += 1
        return 0.123456789012 + counter[0] * 1e-6

    def account_keys():
        return {k: num() for k in ACCOUNT6}

    def view():
        return {**account_keys(), "mean_ret": num()}

    def nontrade(i):
        return {
            "candidates": 40 + i,
            "f_skipped": 3 + i,
            "reasons": {r: i + j for j, r in enumerate(REASONS)},
            "only_arm_f_skipped": i,
            "only_production_f_skipped": i + 1,
            "any_k_f_skipped_share": num(),
        }

    def structure(i):
        return {
            **account_keys(),
            "trades": 100 + i,
            "views": {v: view() for v in ("F", "mid", "harsh")},
            "nontrades": nontrade(i),
        }

    def account(i):
        return {
            **account_keys(),
            "trades": 100 + i,
            "views": {v: view() for v in VIEWS6},
            "nonpositive_debit": {d: i for d in DEBITS},
        }

    def cell(i):
        return {"account": account(i), "structures": {s: structure(i) for s in STRUCTS}}

    def flex_side(i):
        return {
            "views": {v: view() for v in VIEWS6},
            "nonpositive_debit": 1,
            "nontrades": {s: nontrade(i) for s in STRUCTS},
        }

    def phi_block(i):
        return {
            "recovery": {"recovered": i, "recovered_ret": num(), "taken_ret": num()},
            "accounts": {
                f"P{p}": {
                    "fallback": num(),
                    "base": num(),
                    "f": {side: flex_side(i) for side in ("fallback", "base")},
                }
                for p in range(periods)
            },
            "t9": [
                {**{f"k{j}": num() for j in range(13)}, "rho": {f"r{j}": num() for j in range(4)}}
                for _ in range(21)
            ],
        }

    def flex_label(i):
        return {
            "factors": {s: num() for s in STRUCTS},
            "choice": {"phi": 0.9, "flags": []},
            "phis": {str(phi): phi_block(i) for phi in PHIS[:phis]},
        }

    return {
        "results": {f"L{j}": {f"P{p}": cell(p) for p in range(periods)} for j in range(labels)},
        "flex": {f"F{j}": flex_label(j) for j in range(5)},
        "stage": "inner",
        "inputs_hash": "h",
        "t8": {
            "quantiles": [{"q": q, "value": num()} for q in range(60)],
            "buckets": [],
            "declines": [],
            "deviation_unavailable": 0,
        },
    }


def test_widened_inner_summary_is_over_the_default_bound_and_under_the_summary_bound():
    body = _summary_body()
    text = json.dumps(body, sort_keys=True, indent=2)
    size = len(text.encode())
    print(f"widened inner summary: {size} bytes")
    assert receipts.MAX_RECEIPT_BYTES < size < receipts.SUMMARY_MAX_BYTES // 2


def test_stage_summary_round_trips_above_one_mib(tmp_path):
    body = _summary_body()
    path = tmp_path / "inner_summary.json"
    written = receipts.write_receipt(path, body)
    assert written["content_hash"] == receipts.receipt_hash(body)
    assert receipts.load_receipt(path) == written
    assert {k: v for k, v in receipts.load_receipt(path).items() if k != "content_hash"} == body
    # The same body under a non-summary name keeps the one-MiB bound and is refused without a file.
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(sv.Refusal) as caught:
        receipts.write_receipt(other / "tuning_C.json", body)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == "tuning_receipt_too_large"
    assert list(other.iterdir()) == []


def test_summary_over_its_bound_is_refused_at_write_and_unreadable_at_load(tmp_path):
    big = {**BODY, "pad": "x" * receipts.SUMMARY_MAX_BYTES}
    path = tmp_path / "outer_summary.json"
    with pytest.raises(sv.Refusal) as caught:
        receipts.write_receipt(path, big)
    assert caught.value.code == CONFLICT
    assert caught.value.details == {"reason": "tuning_receipt_too_large", "path": str(path)}
    assert list(tmp_path.iterdir()) == []
    # A well-formed, correctly hashed receipt over the summary bound, written by hand: the size cap alone refuses it on load.
    full = dict(big, content_hash=receipts.receipt_hash(big))
    path.write_bytes((json.dumps(full, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    assert path.stat().st_size > receipts.SUMMARY_MAX_BYTES
    with pytest.raises(sv.Refusal) as caught:
        receipts.load_receipt(path)
    assert caught.value.code == CONFLICT
    assert caught.value.details["reason"] == UNREADABLE


def test_non_summary_names_keep_the_one_mib_bound(tmp_path):
    assert receipts._limit(tmp_path / "tuning_B.json") == receipts.MAX_RECEIPT_BYTES
    assert receipts._limit(tmp_path / "outer_summary.json") == receipts.SUMMARY_MAX_BYTES
