#!/usr/bin/env python3
"""Repeat the 14 paper-table routes with the original benchmark's workers."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import io
import os
import shutil
import signal
from pathlib import Path
from statistics import mean, stdev
import sys

PICKS = {
    "resnet20": (0, 1, 2, 3),
    "vgg11": (0, 1, 3, 7, 15),
    "lenet5": (0, 1, 2, 3, 4),
}
OPS = ("isolate", "compact", "merge", "merge_direct4")
ARCHIVE_FILES = ("command.json", "gnu-time.csv", "measurement.json",
                 "output/metrics.csv", "output/ops.csv", "output/logits.csv")


def get_runner(baseline):
    sys.path.insert(0, str(baseline.parents[2]))
    import run_batch_intra_benchmark
    return run_batch_intra_benchmark


def ordered_routes(tasks):
    indexed = {(t["network"], t["bits"]): t for t in tasks}
    return [indexed[(model, bits)] for model, ids in PICKS.items() for bits in ids]


def task_order(tasks):
    groups = [[t for t in tasks if t["network"] == model] for model in PICKS]
    return [
        {"repeat": number, "task": task, "job_id": f"{task['route_id']}:repeat-{number}"}
        for number in (2, 3)
        for group in groups
        for task in (group[1:] + group[:1] if number == 2 else list(reversed(group)))
    ]


def run_entry(job):
    task = job["task"]
    return {
        **{name: task[name] for name in ("network", "route_id", "bits", "batch_size", "merge_positions")},
        "job_id": job["job_id"], "repeat": job["repeat"], "status": "pending",
        "start_time": None, "finish_time": None, "exit_code": None,
        "raw_result_path": None, "log_path": None, "error_message": None, "attempt_count": 1,
    }


def write_csv(m, path, data, fields):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(data)
    m.atomic_write(path, buffer.getvalue())


def read_original(m, baseline):
    manifest = m.json_read(baseline / "queue/route_manifest.json")
    meta = m.json_read(baseline / "metadata/experiment_config.json")
    state = m.json_read(baseline / "queue/queue_status.json")
    if state["overall_status"] != "completed" or state["success_routes"] != len(manifest):
        raise m.GlobalFailure("original 25-route benchmark is not complete")
    if meta["omp_environment"] != {
        "OMP_NUM_THREADS": "8", "OMP_THREAD_LIMIT": "8", "OMP_DYNAMIC": "FALSE",
    }:
        raise m.GlobalFailure("unexpected OpenMP benchmark settings")
    m.verify_run(baseline, meta, manifest, state)
    return meta, ordered_routes(manifest)


def original_result(root, task):
    return root / "raw" / task["network"] / task["route_id"] / "attempt-01" / "measurement.json"


def copy_original(m, baseline, destination, tasks):
    copies = {}
    for task in tasks:
        original = original_result(baseline, task).parent
        target = original_result(destination, task).parent
        artifacts = [(original / name, target / name) for name in ARCHIVE_FILES]
        name = f"{task['route_id']}.attempt-01"
        artifacts += [
            (baseline / "logs" / task["network"] / (name + ".log"),
             destination / "logs" / task["network"] / (name + ".log")),
            (baseline / "correctness" / task["network"] / (name + ".json"),
             destination / "correctness" / task["network"] / (name + ".json")),
        ]
        for source, copy in artifacts:
            m.ensure_file(source)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, copy)
            digest = m.sha(source)
            if digest != m.sha(copy):
                raise m.GlobalFailure(f"original copy differs: {source}")
            copies[str(copy.relative_to(destination))] = digest
    return copies


def stats_rows(m, directory, tasks, state):
    book = {task["route_id"]: [(1, original_result(directory, task))] for task in tasks}
    for row in state["routes"]:
        if row["raw_result_path"]:
            path = Path(row["raw_result_path"])
            if path.is_file():
                book[row["route_id"]].append((row["repeat"], path))
    trials, timing, resources = [], [], []
    for task in tasks:
        route_rows = []
        for number, path in book[task["route_id"]]:
            raw = m.json_read(path)
            if (raw["route_id"], raw["image_indices"], raw["thread_count"]) != (
                    task["route_id"], task["image_indices"], 8):
                raise m.GlobalFailure(f"measurement metadata disagrees with the run plan: {path}")
            if raw["route_fingerprint"] != task["plan"]["route_fingerprint"]:
                raise m.GlobalFailure(f"route fingerprint differs: {path}")
            row = {k: raw.get(k) for k in (
                "network", "route_id", "bits", "batch_size", "status", "forward_s", "avg_forward_s",
                "peak_rss_kib", "wall_s", "thread_count", "error_message"
            )}
            row.update(repeat=number, measurement=str(path.relative_to(directory)),
                       image_indices=" ".join(map(str, raw["image_indices"])))
            row["predictions_matching_labels"] = raw.get("correctness", {}).get("predictions_matching_labels")
            if raw["status"] == "success":
                operations = m.table(path.parent / "output/ops.csv")
                packing_s = sum(float(x["seconds"]) for x in operations if x["op"] in OPS)
                after_join_s = sum(float(x["seconds"]) for x in operations
                                   if x["op"] == "bootstrap" and x["layer"].startswith("after_join"))
                row.update(packing_s=packing_s, packing_percent=100 * packing_s / raw["forward_s"],
                           after_join_bootstrap_s=after_join_s, peak_rss_gb=raw["peak_rss_kib"] * 1024 / 1e9)
                route_rows.append(row)
            trials.append(row)
        if len({r["repeat"] for r in route_rows}) != len(route_rows):
            raise m.GlobalFailure(f"duplicate valid repeat: {task['route_id']}")
        if not route_rows:
            raise m.GlobalFailure(f"original reference measurement is invalid: {task['route_id']}")
        forward = [r["forward_s"] for r in route_rows]
        ratios = [r["packing_percent"] for r in route_rows]
        n = len(forward)
        shared = {k: task[k] for k in ("network", "route_id", "bits", "batch_size")}
        shared.update(merge_positions=" → ".join(task["merge_positions"]), n=n, complete=n == 3)
        std = stdev(forward) if n > 1 else None
        batch = task["batch_size"]
        timing.append({**shared, "forward_mean_s": mean(forward), "forward_sd_s": std,
                       "per_image_mean_s": mean(forward) / batch,
                       "per_image_sd_s": std / batch if std is not None else None})
        resources.append({**shared, "packing_mean_s": mean(r["packing_s"] for r in route_rows),
                          "packing_percent_mean": mean(ratios),
                          "packing_percent_sd": stdev(ratios) if n > 1 else None,
                          "peak_rss_max_gb": max(r["peak_rss_gb"] for r in route_rows),
                          "after_join_bootstrap_mean_s": mean(r["after_join_bootstrap_s"] for r in route_rows)})
    return trials, timing, resources


def publish(m, directory, tasks, state):
    m.persist(directory, state)
    trials, timing, resources = stats_rows(m, directory, tasks, state)
    out = directory / "summary"
    columns = ("network", "route_id", "bits", "batch_size", "repeat", "status", "image_indices",
               "thread_count", "forward_s", "avg_forward_s", "wall_s", "peak_rss_kib", "peak_rss_gb",
               "packing_s", "packing_percent", "after_join_bootstrap_s", "predictions_matching_labels",
               "measurement", "error_message")
    write_csv(m, out / "measurements.csv", trials, columns)
    write_csv(m, out / "table_5_2.csv", timing, tuple(timing[0]))
    write_csv(m, out / "table_5_4.csv", resources, tuple(resources[0]))
    m.json_write(out / "paper_tables.json", {
        "complete": all(row["complete"] for row in timing),
        "measurements": trials, "table_5_2": timing, "table_5_4": resources,
    })


def prepare(m, baseline):
    with m.locked(m.OUTPUT / ".queue.lock"):
        m.active_experiments()
        meta, tasks = read_original(m, baseline)
        jobs = task_order(tasks)
        if len(tasks) != 14 or len(jobs) != 28:
            raise m.GlobalFailure("expected 14 unique routes and 28 repeats")
        directory = m.OUTPUT / ("run_" + datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
                                + "_paper_repeats")
        directory.mkdir()
        for name in m.SUBDIRS:
            (directory / name).mkdir()
        for name in ("raw", "correctness", "logs"):
            for model in PICKS:
                (directory / name / model).mkdir()
        old_hashes = copy_original(m, baseline, directory, tasks)
        for source in sorted((baseline / "metadata").iterdir()):
            if source.is_file():
                shutil.copy2(source, directory / "metadata" / source.name)
        shutil.copy2(Path(__file__), directory / "metadata/repeat_paper_routes.py")
        m.json_write(directory / "metadata/repeat_protocol.json", {
            "baseline_run": str(baseline), "prepared_time": m.now(), "preflight_original_match": True,
            "original_result_sha256": old_hashes, "thread_count": 8, "repeats_per_route": 3,
            "env": meta["omp_environment"], "runner_sha256": m.sha(Path(m.__file__)),
            "formulas": {"time": "arithmetic mean and sample standard deviation of forward_s",
                         "per_image": "forward_s / original batch_size per run",
                         "packing": "arithmetic mean of per-run 100 * (isolate + compact + merge + merge_direct4) / forward_s",
                         "memory": "maximum of process peak RSS values, decimal GB"},
        })
        state = {
            "run_id": directory.name, "queue_pid": None, "start_time": None, "finish_time": None,
            "overall_status": "pending", "current_route": None, "current_repeat": None,
            "routes": [run_entry(job) for job in jobs],
        }
        m.json_write(directory / "queue/route_manifest.json", jobs)
        m.json_write(directory / "queue/dry_run_commands.json", [{
            "job_id": job["job_id"], "argv": m.timed_command(job["task"], meta["paths"],
            original_result(directory, job["task"]).parent.with_name(f"attempt-{job['repeat']:02}"))}
            for job in jobs])
        publish(m, directory, tasks, state)
        print(f"READY {directory} routes={len(tasks)} new_workers={len(jobs)}", flush=True)


def stop_incomplete(m, directory, tasks, state, reason):
    for row in state["routes"]:
        if row["status"] == "running":
            row.update(status="interrupted", finish_time=m.now(), error_message=reason)
    state.update(overall_status="aborted", finish_time=m.now(), current_route=None,
                 current_repeat=None, error_message=reason)
    publish(m, directory, tasks, state)


def execute(m, baseline, directory, resume):
    directory = m.under_output(directory)
    if directory == baseline:
        raise m.GlobalFailure("refusing to run in the original baseline directory")
    with m.locked(m.OUTPUT / ".queue.lock") as root_lock, m.locked(directory / "queue/.run.lock") as run_lock:
        m.active_experiments()
        meta, tasks = read_original(m, baseline)
        jobs = m.json_read(directory / "queue/route_manifest.json")
        state = m.json_read(directory / "queue/queue_status.json")
        protocol = m.json_read(directory / "metadata/repeat_protocol.json")
        if (protocol["baseline_run"] != str(baseline) or jobs != task_order(tasks)
                or [j["job_id"] for j in jobs] != [r["job_id"] for r in state["routes"]]):
            raise m.GlobalFailure("repeat directory and manifest do not match the selected routes")
        if not resume and state["overall_status"] != "pending":
            raise m.GlobalFailure("run already launched; use --resume only if it stopped")
        if resume and state["overall_status"] in {"completed", "completed_with_failures"}:
            raise m.GlobalFailure("run already finished")
        for filename, digest in protocol["original_result_sha256"].items():
            if m.sha(directory / filename) != digest:
                raise m.GlobalFailure(f"baseline evidence copy changed: {filename}")
        labels = m.label_sets(meta["paths"])
        reference = {}
        for task in tasks:
            if task["bits"] == 0:
                original = m.json_read(original_result(directory, task))
                reference[task["network"]] = {r["image"]: r for r in original["correctness"]["images"]}
        for row in state["routes"]:
            if row["status"] in {"running", "interrupted"}:
                record = m.read_measurement(directory, row)
                if record and record["status"] in {"success", "failed"}:
                    row.update(status=record["status"], finish_time=record["finish_time"],
                               exit_code=record["exit_code"], error_message=record.get("error_message"))
                else:
                    row["status"] = "interrupted"
        state.update(queue_pid=os.getpid(), start_time=state["start_time"] or m.now(),
                     overall_status="running", finish_time=None, error_message=None)
        publish(m, directory, tasks, state)
        print(f"REPEAT_QUEUE_STARTED pid={state['queue_pid']} {directory}", flush=True)
        signal.signal(signal.SIGTERM, m.interrupted)
        try:
            for job, entry in zip(jobs, state["routes"]):
                if entry["status"] not in {"pending", "interrupted"}:
                    continue
                task = job["task"]
                model = task["network"]
                state["current_repeat"] = job["repeat"]
                print(f"NEXT {job['job_id']}", flush=True)
                result = m.measure(directory, entry, task, meta, labels[model], reference[model],
                                   state, (root_lock, run_lock))
                state.update(current_route=None, current_repeat=None)
                publish(m, directory, tasks, state)
                print(f"{result['status'].upper()} {job['job_id']} forward_s={result['forward_s']}", flush=True)
        except KeyboardInterrupt:
            stop_incomplete(m, directory, tasks, state, "queue interrupted")
            raise
        except Exception as error:
            stop_incomplete(m, directory, tasks, state, str(error))
            raise
        counts = Counter(row["status"] for row in state["routes"])
        state.update(overall_status="completed" if counts["success"] == 28 else "completed_with_failures",
                     finish_time=m.now(), current_route=None, current_repeat=None)
        publish(m, directory, tasks, state)
        print(f"REPEAT_QUEUE_FINISHED successes={counts['success']} failures={counts['failed']}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "run"))
    p.add_argument("baseline", type=Path)
    p.add_argument("directory", type=Path, nargs="?")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    baseline = args.baseline.resolve(strict=True)
    m = get_runner(baseline)
    m.under_output(baseline)
    if args.action == "prepare":
        if args.directory or args.resume:
            p.error("prepare takes the baseline only")
        prepare(m, baseline)
    else:
        if not args.directory:
            p.error("run requires a prepared directory")
        execute(m, baseline, args.directory, args.resume)


if __name__ == "__main__":
    main()
