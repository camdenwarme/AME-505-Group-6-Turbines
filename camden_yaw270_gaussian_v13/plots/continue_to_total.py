"""Wait for an active sweep, then continue all its setups to a total update target."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from plots import sweep_tools as sweeps
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--target", type=int, required=True)
    args = parser.parse_args()
    source = args.manifest.resolve()
    destination = source.parent.with_name(source.parent.name + f"_to{args.target}")
    # A kernel refresh or repeated cell execution must not launch duplicate runs.
    with source.with_name(f"queue_to{args.target}.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("This continuation is already queued.", flush=True)
            return
        if (destination / "manifest.json").exists():
            print("Continuation already launched:", destination, flush=True)
            return
        print("Waiting for the current sweep to finish; target:", args.target, flush=True)
        while True:
            previous = json.loads(source.read_text())
            failures = [r for r in previous["runs"] if r.get("exit_code", 0) != 0]
            if failures:
                raise RuntimeError("Source training failed; inspect its logs before continuing.")
            ready = all(r.get("exit_code") == 0 and
                        r.get("completed_updates", 0) >= previous["update_rounds"]
                        for r in previous["runs"])
            if ready:
                break
            time.sleep(10)
        totals = {sweeps._update_offset(previous) + int(r["completed_updates"])
                  for r in previous["runs"]}
        if len(totals) != 1:
            raise RuntimeError("Setups have different completed update counts.")
        remaining = args.target - totals.pop()
        if remaining <= 0:
            print("Target already reached.", flush=True)
            return
        manifest = sweeps.continue_sweep(source, additional_updates=remaining, directory=destination)
        print("ACTIVE_MANIFEST", manifest, flush=True)
        while any(p.poll() is None for p in sweeps._LIVE.values()):
            time.sleep(10)
            sweeps.refresh_sweep(manifest)
        print(sweeps.sweep_status(manifest).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
