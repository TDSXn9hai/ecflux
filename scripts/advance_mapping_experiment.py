"""Bounded single-instance CKA completion -> mapped ridge prefit -> M/F comparison."""
import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.teacher_alignment_driver import CODE, STOP
from scripts.task1_driver import atomic, run_command, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    if not root.is_absolute() or root.name != "teacher_align_20261207":
        raise ValueError("approved absolute experiment root required")
    with (root / ".mapping_pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = root / "mapping_pipeline_status.json"
        if state.exists():
            raise ValueError("mapping pipeline already launched; do not duplicate")
        status = lambda stage, **extra: atomic(state, {"pid": os.getpid(), "stage": stage, **extra})
        mapping = root / "layer_selection_M_v2/summary.json"
        status("waiting_fully_bound_CKA_mapping")
        wait_stop = min(STOP - 6 * 3600, time.time() + 4 * 3600)
        while not mapping.is_file():
            if time.time() >= wait_stop:
                status("stopped", reason="mapping wait budget expired")
                raise TimeoutError("mapping deadline")
            time.sleep(20)
        from scripts.mapping_protocol import validated_mapping
        layers = validated_mapping(mapping, root)
        status("prefitting_mapped_projectors", teacher_layers=layers)
        python = str(CODE / ".venv-task1/bin/python")
        env = os.environ | {"OMP_NUM_THREADS": "2", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        try:
            stop = min(STOP, time.time() + 4 * 3600)
            run_command([python, "scripts/fit_hidden_alignment.py", "--root", str(root), "--out", str(root / "prefit_M"),
                         "--mapping", str(mapping), "--deadline-utc", datetime.fromtimestamp(stop, timezone.utc).isoformat()],
                        cwd=CODE, env=env | {"CUDA_VISIBLE_DEVICES": "3"}, timeout=max(1, stop - time.time()))
            status("running_M_F_calibration_probe_and_training", teacher_layers=layers)
            run_command([python, "scripts/run_projector_P.py", "--root", str(root), "--mapped"],
                        cwd=CODE, env=env, timeout=max(1, STOP - time.time()))
            status("M_F_complete_pending_review", teacher_layers=layers)
        except BaseException as error:
            status("stopped", reason=str(error))
            raise


if __name__ == "__main__":
    main()
