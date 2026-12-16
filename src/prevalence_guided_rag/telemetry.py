"""Per-job telemetry sidecar (standard library only): GPU, CPU/RAM of the job's processes, progress.

Started in the background by rendered job scripts. Every interval it appends one JSON line to
<run>/telemetry.jsonl and exits when the watched process ends. It never touches experiment data.
"""
import json
import os
import subprocess
import time
from pathlib import Path

PROGRESS_KEYS = ("status", "phase", "done", "total", "new", "samples_per_second", "eta_seconds",
                 "current_layer", "newly_completed_layers", "skipped_layers", "target_layers",
                 "current_label", "current_estimator", "completed_fits", "total_fits", "best_validation")
GPU_FIELDS = ("index", "name", "utilization_gpu", "memory_used_mib", "memory_total_mib", "power_w", "temperature_c")


def gpu_sample():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,"
                              "power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode:
        return None
    rows = []
    for line in out.stdout.strip().splitlines():
        values = [v.strip() for v in line.split(",")]
        if len(values) != len(GPU_FIELDS):
            continue
        row = dict(zip(GPU_FIELDS, values))
        for key in GPU_FIELDS[2:]:
            try:
                row[key] = float(row[key])
            except ValueError:
                row[key] = None
        rows.append(row)
    return rows


def process_tree(root):
    children = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            except OSError:
                continue
            children.setdefault(int(fields[1]), []).append(int(entry.name))
    tree, stack = [], [root]
    while stack:
        pid = stack.pop()
        tree.append(pid)
        stack.extend(children.get(pid, []))
    return tree


def cpu_memory(pids):
    ticks, rss = 0, 0
    page = os.sysconf("SC_PAGE_SIZE")
    for pid in pids:
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            ticks += int(fields[11]) + int(fields[12])
            rss += int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * page
        except (OSError, IndexError, ValueError):
            continue
    return ticks / os.sysconf("SC_CLK_TCK"), rss


def progress_files(run):
    files = [p for pattern in ("*/progress.json", "*/*/progress.json") for p in run.glob(pattern)]
    return sorted(files)[:8]


def read_progress(run):
    found = {}
    for path in progress_files(run):
        try:
            if path.stat().st_size > 2_000_000:
                continue
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        found[str(path.relative_to(run))] = {k: value[k] for k in PROGRESS_KEYS if k in value}
    return found


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] not in {"Z", "X"}
    except (OSError, IndexError):
        return False


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--pid", required=True, type=int)
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args(argv)
    sink_path = args.run / "telemetry.jsonl"
    allocated = os.environ.get("SLURM_CPUS_PER_TASK")
    last_cpu, last_time = None, None
    while alive(args.pid):
        now = time.monotonic()
        cpu_seconds, rss = cpu_memory(process_tree(args.pid))
        cores = (cpu_seconds - last_cpu) / (now - last_time) if last_cpu is not None else None
        last_cpu, last_time = cpu_seconds, now
        row = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "job_id": os.environ.get("SLURM_JOB_ID"), "node": os.environ.get("SLURMD_NODENAME"),
               "cpus_allocated": int(allocated) if allocated and allocated.isdigit() else None,
               "cpu_cores_used": round(cores, 3) if cores is not None else None,
               "rss_gib": round(rss / 1024**3, 3), "memory_allocated_mib": os.environ.get("SLURM_MEM_PER_NODE"),
               "gpus": gpu_sample(), "progress": read_progress(args.run)}
        with sink_path.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(row) + "\n")
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
