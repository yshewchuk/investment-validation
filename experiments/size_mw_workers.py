"""EXP-191 #3425: ``--model all`` runs a stage's model arms, M0 first, then every other distinct ``run_as`` arm of the prepared population through worker_pool.ordered_map. Manual-only: consumed by EXP-191 run.py.
Each arm is one whole single-arm run of run.py (its own guard, bounded check, sources, quote reader, refusals and receipts), writing only models/<arm>/. Months inside an arm stay serial.
Order: the pool admission (INVALID_EXPERIMENT_SPEC, before any arm, read or write), M0 (its refusals are the run's; no other arm starts), population.json, the other arms in design order.
The earliest refusal in arm order is raised, naming the arm, and queued and running arms are stopped. A stage commits by its summary, written last, so a stopped arm has none; arms already committed stay (with workers > 1 that can include arms after the refused one). A dead worker refuses RESOURCE_UNAVAILABLE.
workers=1 (the default; the memory settings are ignored) runs the arms in the calling process. ``worker_memory_bytes`` bounds one arm process and admission is workers x it <= ``memory_cap_bytes``; the enclosing bounded_run enforces RSS."""
import contextlib
import io
import json
import runpy
from pathlib import Path

from engine.v2.research.progress import decision
from experiments import size_mw_arms as arms, size_pnl_receipts as receipts
from experiments.size_pnl_shortvol import Refusal
from experiments.worker_pool import ordered_map

RUN = Path(__file__).resolve().parent / "EXP-191_model_x_width_short_vol" / "run.py"


def _arm_task(item):
    """(arm, exit code, the run's JSON document) of one single-arm run.py call; the item is (arm, argv) and argv ends with --model ARM --workers 1."""
    arm, argv = item
    main = runpy.run_path(str(RUN))["main"]  # its __main__ block does not run
    with contextlib.redirect_stdout(io.StringIO()) as out: code = main(list(argv))
    return (arm, code, json.loads(out.getvalue()))


def _check(got):
    arm, code, doc = got
    if code: raise Refusal(doc["refused"], f"{arm}: {doc['message']}", {"reason": doc["reason"], "arm": arm})
    return doc


def run_arms(argv, out_dir, *, workers=1, worker_memory_bytes=None, memory_cap_bytes=None) -> dict:
    """``argv`` is run.py's arguments for an inner or outer stage; the model, --out-dir and worker flags of each arm are appended (the last one wins). Returns {"stage", "model": "all", "arms": the arm summaries, M0 first}."""
    if type(workers) is int and workers == 1: worker_memory_bytes = memory_cap_bytes = 1

    def fan(models):  # admission runs in this call, before any arm
        items = [(m, [*argv, "--out-dir", str(out_dir), "--model", m, "--workers", "1"]) for m in models]
        return list(ordered_map(_arm_task, items, workers=workers, worker_memory_bytes=worker_memory_bytes, memory_cap_bytes=memory_cap_bytes,
                                name="size_mw arms", check=_check, crash_message="EXP-191 arm worker process exited unexpectedly"))

    done = fan(["M0"])
    pop = receipts.load_receipt(Path(out_dir) / "receipts" / "population.json")  # M0's run has just validated it
    rest = [m for m in dict.fromkeys(pop["arms"][a]["run_as"] for a in arms.ARMS) if m != "M0"]
    decision("size_mw arms", f"M0 done; then arms={','.join(rest)} workers={workers}")
    done += fan(rest)
    return {"stage": done[0]["stage"], "model": "all", "arms": done}
