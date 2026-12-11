#!/usr/bin/env python3
"""Run the chapter 3 candidate routes once each, in independent serial workers."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import fcntl
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import struct
import subprocess
import sys
import time

from network_config import load_config, routes_for

ROOT = Path(__file__).resolve().parent.parent
NETWORKS, _ = load_config()
OUTPUT = ROOT / "auto/outputs/batch_intra_benchmark"
MODELS = {"resnet20": 4, "vgg11": 16, "lenet5": 5}
ENV = {**os.environ, "OMP_NUM_THREADS": "8", "OMP_THREAD_LIMIT": "8", "OMP_DYNAMIC": "FALSE", "LC_ALL": "C"}
GNU_TIME = Path("/usr/bin/time")
SUBDIRS = ("summary", "raw", "logs", "correctness", "metadata", "queue")


class GlobalFailure(RuntimeError):
    pass


class RouteFailure(RuntimeError):
    pass


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def run_text(*command, cwd=ROOT):
    return subprocess.check_output(command, cwd=cwd, env=ENV, text=True)


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as file:
        file.write(value)
        file.flush()
        os.fsync(file.fileno())
    temp.replace(path)


def json_write(path, value):
    atomic_write(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def under_output(directory):
    directory = directory.resolve(strict=True)
    if directory.parent != OUTPUT.resolve():
        raise GlobalFailure(f"run directory is outside {OUTPUT}: {directory}")
    return directory


def locked(path):
    file = path.open("a", encoding="utf-8")
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        file.close()
        raise GlobalFailure(f"a benchmark queue or worker holds {path}") from error
    return file


def ensure_file(path, *, executable=False):
    if not path.is_file() or not path.stat().st_size or not os.access(path, os.R_OK):
        raise GlobalFailure(f"required file is absent, empty or unreadable: {path}")
    if executable and not os.access(path, os.X_OK):
        raise GlobalFailure(f"required file is not executable: {path}")


def active_experiments():
    rows = run_text("ps", "-eo", "pid=,stat=,comm=").splitlines()
    active = []
    for row in rows:
        pid, status, command = row.split(None, 2)
        if status[0] in "TZ":
            continue
        name = command.lower()
        if name.startswith(("resnet20", "vgg11", "lenet5", "check_ckks")):
            active.append(f"{pid}:{command}")
    if active:
        raise GlobalFailure("other active experiment processes: " + ", ".join(active))


def cifar_labels(path):
    ensure_file(path)
    if path.stat().st_size != 10000 * 3073:
        raise GlobalFailure("expected the full CIFAR-10 test batch")
    with path.open("rb") as file:
        labels = []
        for _ in range(10000):
            labels.append(file.read(1)[0])
            file.seek(3072, os.SEEK_CUR)
    if any(value > 9 for value in labels):
        raise GlobalFailure("invalid CIFAR-10 test labels")
    return labels


def mnist_labels(image_path, label_path):
    ensure_file(image_path)
    ensure_file(label_path)
    with image_path.open("rb") as file:
        header = struct.unpack(">4I", file.read(16))
    if header != (2051, 10000, 28, 28) or image_path.stat().st_size != 16 + 10000 * 784:
        raise GlobalFailure("expected the full raw MNIST test image file")
    labels = gzip.decompress(label_path.read_bytes())
    if len(labels) != 10008 or struct.unpack(">2I", labels[:8]) != (2049, 10000) or max(labels[8:]) > 9:
        raise GlobalFailure("invalid MNIST test labels")
    return list(labels[8:])


def label_sets(paths):
    cifar = cifar_labels(Path(paths["cifar"]))
    return {"resnet20": cifar, "vgg11": cifar,
            "lenet5": mnist_labels(Path(paths["mnist"]), Path(paths["mnist_labels"]))}


def key_inventory(paths):
    inventory = {}
    for model, stages in (("resnet20", 3), ("vgg11", 5)):
        directory = Path(paths[model + "_keys"])
        files = [
            "crypto-context.bin", "public-key.bin", "secret-key.bin", "mult-keys.bin", "sum-keys.bin",
            "num_slots.txt", "mult_depth.txt", "level_budget.txt", "security.txt",
            *[f"rotation_keys_layer{i}.bin" for i in range(1, stages + 1)], "rotation_keys_fc_layer.bin",
        ]
        for name in files:
            path = directory / name
            ensure_file(path)
            stat = path.stat()
            entry = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            if path.suffix == ".txt":
                entry["sha256"] = sha(path)
            inventory[str(path)] = entry
        if int((directory / "num_slots.txt").read_text().strip()) != NETWORKS[model].slots:
            raise GlobalFailure(f"{model} key metadata slots do not match the route configuration")
    return inventory


def source_hashes():
    tracked = run_text("git", "ls-files", "-z", "--", "CMakeLists.txt", "src", "include",
                       "examples", "cmake").split("\0")
    top = (ROOT / "auto").iterdir()
    paths = {ROOT / name for name in tracked if name}
    paths.update(p for p in top if p.is_file() and
                 (p.suffix in {".py", ".json", ".cpp", ".h", ".inc"} or p.name == "CMakeLists.txt"))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def weight_hashes():
    result = {}
    for model in MODELS:
        weights = sorted((ROOT / "weights" / model).glob("*.csv"))
        if not weights:
            raise GlobalFailure(f"missing CSV weights for {model}")
        result[model] = {p.name: sha(p) for p in weights}
    return result


def build_manifest(paths, first):
    probe = Path(paths["build"]) / "route_probe"
    ensure_file(probe, executable=True)
    tasks = []
    for model, size in MODELS.items():
        worker = Path(paths["build"]) / f"{model}_auto"
        ensure_file(worker, executable=True)
        routes, rejected = routes_for(NETWORKS[model])
        if len(routes) != size or rejected:
            raise GlobalFailure(f"expected {size} accepted routes for {model}")
        for bits, plan in sorted(routes.items(), key=lambda pair: (pair[1]["images"], pair[0])):
            actual = json.loads(run_text(str(probe), model, str(bits)))
            if actual != plan:
                raise GlobalFailure(f"Python/C++ route mismatch: {model}/{bits}")
            if model == "lenet5":
                layouts = [list(map(int, line.split()))
                           for line in run_text(str(worker), "--check-plan", str(bits)).splitlines()]
                if layouts != [[p["count"], p["stride"]] for p in plan["phase_layouts"]]:
                    raise GlobalFailure(f"LeNet5 worker layout mismatch: {bits}")
            batch = plan["images"]
            if not 0 <= first <= 10000 - batch:
                raise GlobalFailure(f"input range is outside the test dataset: {model}/{bits}")
            tasks.append({"network": model, "route_id": plan["route_id"], "bits": bits,
                          "batch_size": batch, "image_indices": list(range(first, first + batch)),
                          "merge_positions": [m["after"] for m in plan["merges"]],
                          "merge_strategy": [m["operation"] for m in plan["merges"]],
                          "worker": str(worker), "plan": plan})
    return tasks


def command_for(task, paths, output):
    args = [task["worker"], str(ROOT)]
    if task["network"] == "lenet5":
        args.append(paths["mnist"])
    else:
        args.extend((paths["cifar"], paths[task["network"] + "_keys"]))
    args.extend((str(output), str(task["bits"]), str(task["image_indices"][0])))
    return args


def configure(args):
    if sys.version_info < (3, 11):
        raise GlobalFailure("the benchmark queue requires Python 3.11 or later")
    paths = {name: str(getattr(args, name).resolve()) for name in
             ("build", "cifar", "mnist", "mnist_labels", "resnet20_keys", "vgg11_keys")}
    build = Path(paths["build"])
    ensure_file(GNU_TIME, executable=True)
    run_text(str(GNU_TIME), "--version")
    active_experiments()
    label_sets(paths)
    keys = key_inventory(paths)
    tasks = build_manifest(paths, args.first)
    binaries = {model: sha(build / f"{model}_auto") for model in MODELS}
    linkage = {model: run_text("ldd", str(build / f"{model}_auto")) for model in MODELS}
    if any("not found" in text for text in linkage.values()):
        raise GlobalFailure("a benchmark worker has unresolved shared libraries")
    metadata = {
        "source_revision": run_text("git", "rev-parse", "HEAD").strip(),
        "paths": paths, "first_image": args.first, "worker_sha256": binaries,
        "omp_environment": {key: ENV[key] for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OMP_DYNAMIC")},
        "thread_count": int(ENV["OMP_NUM_THREADS"]), "one_measurement_per_route": True,
        "host": platform.uname()._asdict(), "memory": Path("/proc/meminfo").read_text(),
        "free_disk_bytes": shutil.disk_usage(ROOT).free, "key_file_metadata": keys,
        "weights_sha256": weight_hashes(),
        "dataset_sha256": {key: sha(Path(paths[key])) for key in ("cifar", "mnist", "mnist_labels")},
        "ckks_parameters": {
            **{model: {name: (Path(paths[model + "_keys"]) / name).read_text().strip()
                       for name in ("security.txt", "level_budget.txt", "mult_depth.txt", "num_slots.txt")}
               for model in ("resnet20", "vgg11")},
            "lenet5": {"source": "auto/lenet5_auto.cpp HEController::HEConfig",
                       "ring_dimension": 8192, "slots": 4096, "scaling_mod_bits": 46,
                       "first_mod_bits": 50, "key_switch_digits": 2, "bootstrap_depth_knob": 10,
                       "level_budget": [4, 4], "keys": "generated per worker"},
        },
    }
    hashes = source_hashes()
    if metadata["free_disk_bytes"] <= 0:
        raise GlobalFailure("no disk available for the benchmark")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with locked(OUTPUT / ".queue.lock"):
        active_experiments()
        directory = OUTPUT / datetime.now().astimezone().strftime("run_%Y%m%d_%H%M%S")
        directory.mkdir()
        for folder in SUBDIRS:
            (directory / folder).mkdir()
        for name in ("raw", "logs", "correctness"):
            for model in MODELS:
                (directory / name / model).mkdir()
        meta = directory / "metadata"
        metadata["run_id"] = directory.name
        metadata["prepared_time"] = now()
        json_write(meta / "experiment_config.json", metadata)
        json_write(meta / "input_indices.json", {task["route_id"]: task["image_indices"] for task in tasks})
        json_write(meta / "source_hashes.json", hashes)
        atomic_write(meta / "source_hashes.txt", "".join(f"{value}  {key}\n" for key, value in hashes.items()))
        atomic_write(meta / "source_revision.txt", metadata["source_revision"] + "\n")
        atomic_write(meta / "git_status.txt", run_text("git", "status", "--short", "--branch"))
        shutil.copyfile(ROOT / "auto/network_config.json", meta / "network_config.json")
        atomic_write(meta / "cpu_info.txt", run_text("lscpu"))
        cache = (build / "CMakeCache.txt").read_text()
        build_data = [run_text("cmake", "--version"), run_text(str(GNU_TIME), "--version"), cache]
        for model in MODELS:
            target = build / "CMakeFiles" / f"{model}_auto.dir"
            build_data.extend((target / name).read_text() for name in ("flags.make", "link.txt"))
            build_data.append(linkage[model])
        compiler_path = next(line.split("=", 1)[1] for line in cache.splitlines()
                             if line.startswith("CMAKE_CXX_COMPILER:FILEPATH="))
        build_data.insert(0, run_text(compiler_path, "--version"))
        atomic_write(meta / "build_info.txt", "\n\n".join(build_data))
        json_write(directory / "queue/route_manifest.json", tasks)
        preview = []
        for task in tasks:
            attempt = directory / "raw" / task["network"] / task["route_id"] / "attempt-01"
            preview.append({"route_id": task["route_id"], "argv": timed_command(task, paths, attempt)})
        json_write(directory / "queue/dry_run_commands.json", preview)
        state = {"run_id": directory.name, "start_time": None, "finish_time": None,
                 "queue_pid": None, "overall_status": "pending", "current_route": None,
                 "routes": [{**{k: t[k] for k in ("route_id", "network", "bits", "batch_size", "merge_positions")},
                             "status": "pending", "start_time": None, "finish_time": None,
                             "exit_code": None, "raw_result_path": None, "log_path": None,
                             "error_message": None, "attempt_count": 0} for t in tasks]}
        persist(directory, state)
        atomic_write(directory / "README.md", README)
    print(f"READY {directory} routes={len(tasks)} no inference started", flush=True)


README = """# Three-network intra-batch benchmark

Each listed route has one formal attempt by default. Workers are independent and strictly serial.
The OpenMP environment is fixed to eight threads. The official FHEON baseline is external to
this 25-route dataset. Each network's own bits=0 worker is its no-merge reference.

- forward_s: one worker forward call, after initial keys, offline preparation and input encryption,
  before output decryption. Includes demand-loaded keys, prepared weight reads and trace overhead.
- avg_forward_s: forward_s / batch_size. It is throughput-normalized.
- peak_rss_kib: whole-worker GNU time %M. peak_rss_mb uses decimal MB (KiB * 1024 / 1e6).
- key_loading_s: initial context/key setup, including key generation for LeNet5.
- A successful route passes the trace/layout and output consistency checks. Ground-truth accuracy
  and applicable bits=0 same-index prediction/logit comparisons are reported separately.
  This does not constitute full independent logit equivalence for all images.

See queue/queue_status.json, logs/queue_master.log and summary/all_routes_summary.csv.
Resume with run PATH --resume. Add --retry-failed only for explicit retries.
"""


def persist(directory, state):
    rows = state["routes"]
    tally = Counter(row["status"] for row in rows)
    state.update(total_routes=len(rows), completed_routes=tally["success"] + tally["failed"],
                 success_routes=tally["success"], failed_routes=tally["failed"],
                 pending_routes=tally["pending"], interrupted_routes=tally["interrupted"])
    json_write(directory / "queue/queue_status.json", state)
    json_write(directory / "queue/failed_routes.json", [r for r in rows if r["status"] == "failed"])
    summaries = []
    for row in rows:
        measurement = Path(row["raw_result_path"]) if row["raw_result_path"] else None
        record = json_read(measurement) if measurement and measurement.is_file() else {}
        summaries.append({**record, **row, "thread_count": int(ENV["OMP_NUM_THREADS"])})
    fields = ("network", "route_id", "bits", "batch_size", "merge_positions", "correctness", "status",
              "forward_s", "avg_forward_s", "peak_rss_mb", "peak_rss_kib", "thread_count", "wall_s",
              "start_time", "finish_time", "exit_code", "raw_result_path", "log_path", "error_message")
    for name, selected in [("all_routes", summaries),
                           *((model, [r for r in summaries if r["network"] == model]) for model in MODELS)]:
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in selected:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})
        atomic_write(directory / "summary" / f"{name}_summary.csv", stream.getvalue())
    json_write(directory / "summary/all_routes_summary.json", summaries)


def timed_command(task, paths, attempt):
    return [str(GNU_TIME), "-f", "%M,%e", "-o", str(attempt / "gnu-time.csv"),
            *command_for(task, paths, attempt / "output")]


def table(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def layout(row):
    return int(row["K"]), int(row["stride"])


def expect_trace(task, rows, log):
    plan = task["plan"]
    size = task["batch_size"]
    model = task["network"]
    phases = plan["phase_layouts"]
    merges = plan["merges"]
    if model == "lenet5":
        if not all(value in log for value in
                   (plan["route_id"], plan["route_fingerprint"], plan["config_fingerprint"])):
            raise RouteFailure("LeNet5 worker did not attest to the route and config fingerprints")
        stage_rows = [r for r in rows if (r["op"], r["layer"]) in
                      {("pool", "pool1"), ("pool", "pool2"), ("fc", "fc3")}]
        phase_names = ("pool1", "pool2", "fc3")
    else:
        stage_rows = [r for r in rows if r["op"] == "span" and
                      not r["layer"].startswith("join_stage") and r["layer"] != "head"]
        phase_names = (("prefix", "middle", "suffix_and_head") if model == "resnet20"
                       else tuple(f"stage{i}" for i in range(1, 6)))
    stage_counts = Counter((r["layer"], *layout(r)) for r in stage_rows)
    expected = Counter({(name, p["count"], p["stride"]): size // p["count"]
                        for name, p in zip(phase_names, phases)})
    if stage_counts != expected:
        raise RouteFailure(f"forward stage layout differs from plan: actual={stage_counts}, expected={expected}")

    actual_rows = [r for r in rows if r["op"] in ("merge", "merge_direct4")]
    if model == "resnet20":
        joins = Counter((r["layer"], *layout(r)) for r in rows
                        if r["op"] == "span" and r["layer"].startswith("join_stage"))
        expected_joins = Counter({(f"join_stage{m['stage_index'] + 2}", m["count"], m["stride"]):
                                  size // m["count"] for m in merges})
        if joins != expected_joins:
            raise RouteFailure("ResNet20 join spans differ from plan")
    if model == "lenet5":
        boundary = lambda row: (row["layer"], row["op"])
        tag = lambda step: (step["after"].lower(), "merge_direct4" if step["fanin"] == 4 else "merge")
    elif model == "vgg11":
        boundary = lambda row: (row["stage"], row["op"])
        tag = lambda step: ("after_pool" + str(step["stage_index"] + 1), "merge")
    else:
        boundary = lambda row: (row["layer"], row["op"])
        tag = lambda step: ("join", "merge")
    actual_merges = Counter((*boundary(r), *layout(r), int(r["S"])) for r in actual_rows)
    expected_merges = Counter({(*tag(m), m["count"], m["stride"], m["output_slots"]):
                               size // m["count"] for m in merges})
    if actual_merges != expected_merges:
        raise RouteFailure(f"merge trace differs from plan: actual={actual_merges}, expected={expected_merges}")
    if model == "vgg11":
        heads = [r for r in rows if r["op"] == "span" and r["layer"] == "head"]
        if len(heads) != 1 or layout(heads[0]) != (size, phases[-1]["stride"]):
            raise RouteFailure("VGG11 head layout differs from plan")


def check_outputs(task, path, labels, reference):
    rows = table(path)
    if [int(row["image"]) for row in rows] != task["image_indices"]:
        raise RouteFailure("missing, repeated or unordered sample indices")
    checks = []
    for row in rows:
        index, predicted = int(row["image"]), int(row["prediction"])
        logits = [float(row[f"logit{i}"]) for i in range(10)]
        if not all(math.isfinite(x) for x in logits) or predicted != max(range(10), key=logits.__getitem__):
            raise RouteFailure(f"non-finite logits or invalid argmax at sample {index}")
        item = {"image": index, "prediction": predicted, "truth": labels[index], "logits": logits,
                "matches_truth": predicted == labels[index]}
        if index in reference:
            ref = reference[index]
            item.update(reference_prediction=ref["prediction"],
                        reference_prediction_matches=predicted == ref["prediction"],
                        max_abs_logit_diff=max(abs(x - y) for x, y in zip(logits, ref["logits"])))
        checks.append(item)
    compared = [r for r in checks if "reference_prediction_matches" in r]
    failures = [r["image"] for r in compared if not r["reference_prediction_matches"]]
    return {"status": "reference_prediction_mismatch" if failures else "passed",
            "verified_structure": True, "predictions_matching_labels": sum(r["matches_truth"] for r in checks),
            "evaluated_images": len(checks), "reference": "same-run bits=0, overlapping indices only",
            "reference_compared_images": len(compared), "reference_mismatch_indices": failures, "images": checks}


def check_metrics(task, path, peak_kib, wall_s):
    rows = table(path)
    if len(rows) != 1:
        raise RouteFailure("worker metrics must contain one complete batch")
    row = rows[0]
    if int(row["images"]) != task["batch_size"] or int(row["output_decryptions"]) != 1:
        raise RouteFailure("invalid worker metrics batch size or decryption count")
    values = {name: float(row[column]) for name, column in
              (("forward_s", "forward_s"), ("preparation_s", "offline_s"), ("key_loading_s", "key_loading_s"),
               ("encryption_s", "encrypt_s"), ("decryption_s", "decryption_s"))}
    if any(not math.isfinite(value) or value < 0 for value in values.values()):
        raise RouteFailure("invalid per-batch timing")
    if not 0 < values["forward_s"] <= wall_s or peak_kib <= 0:
        raise RouteFailure("forward time exceeds wall time or peak RSS is invalid")
    if sum(values.values()) > wall_s + 0.02:
        raise RouteFailure("disjoint timing windows exceed wall time")
    return {**values, "avg_forward_s": values["forward_s"] / task["batch_size"]}


def read_measurement(directory, entry):
    result = entry["raw_result_path"]
    if not result:
        return None
    path = Path(result)
    if not path.is_relative_to(directory / "raw"):
        raise GlobalFailure(f"result path is outside the run: {path}")
    return json_read(path) if path.is_file() else None


def verify_run(directory, metadata, tasks, state):
    if metadata["run_id"] != directory.name or state["run_id"] != directory.name:
        raise GlobalFailure("run id does not match directory")
    if len(tasks) != sum(MODELS.values()) or [t["route_id"] for t in tasks] != [
        r["route_id"] for r in state["routes"]
    ]:
        raise GlobalFailure("run manifest and queue status disagree")
    if metadata["omp_environment"] != {key: ENV[key] for key in metadata["omp_environment"]}:
        raise GlobalFailure("OpenMP environment differs from preflight")
    if run_text("git", "rev-parse", "HEAD").strip() != metadata["source_revision"]:
        raise GlobalFailure("Git revision changed since preflight")
    if source_hashes() != json_read(directory / "metadata/source_hashes.json"):
        raise GlobalFailure("sources changed since preflight")
    if weight_hashes() != metadata["weights_sha256"]:
        raise GlobalFailure("weights changed since preflight")
    paths = metadata["paths"]
    if any(sha(Path(paths[key])) != digest for key, digest in metadata["dataset_sha256"].items()):
        raise GlobalFailure("input data changed since preflight")
    if key_inventory(paths) != metadata["key_file_metadata"]:
        raise GlobalFailure("key file metadata changed since preflight")
    for model, digest in metadata["worker_sha256"].items():
        if sha(Path(paths["build"]) / f"{model}_auto") != digest:
            raise GlobalFailure(f"worker binary changed since preflight: {model}")
    if build_manifest(paths, metadata["first_image"]) != tasks:
        raise GlobalFailure("route definitions or worker arguments changed since preflight")


def cancel_worker(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def interrupted(_signal, _frame):
    raise KeyboardInterrupt


def measure(directory, entry, task, metadata, labels, reference, state, locks):
    attempts = directory / "raw" / task["network"] / task["route_id"]
    attempts.mkdir(exist_ok=True)
    existing = [int(path.name.split("-")[1]) for path in attempts.glob("attempt-*")
                if path.name.split("-")[-1].isdigit()]
    attempt_number = max([entry["attempt_count"], *existing]) + 1
    attempt_name = f"attempt-{attempt_number:02}"
    attempt = attempts / attempt_name
    attempt.mkdir()
    log = directory / "logs" / task["network"] / f"{task['route_id']}.{attempt_name}.log"
    result = attempt / "measurement.json"
    command = timed_command(task, metadata["paths"], attempt)
    json_write(attempt / "command.json", {"argv": command, "omp_environment": metadata["omp_environment"]})
    entry.update(status="running", start_time=now(), finish_time=None, exit_code=None, error_message=None,
                 worker_pid=None, log_path=str(log), raw_result_path=str(result), attempt_count=attempt_number)
    state["current_route"] = task["route_id"]
    persist(directory, state)
    print(f"START {entry['start_time']} {task['route_id']} batch={task['batch_size']} attempt={attempt_number}",
          flush=True)

    started = time.monotonic()
    with log.open("xb") as stream:
        proc = subprocess.Popen(command, cwd=ROOT, env=ENV, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                                pass_fds=tuple(lock.fileno() for lock in locks))
        try:
            entry["worker_pid"] = proc.pid
            json_write(directory / "queue/queue_status.json", state)
            entry["exit_code"] = proc.wait()
            wall_s = time.monotonic() - started
        finally:
            cancel_worker(proc)

    reread = {
        **{key: task[key] for key in ("network", "route_id", "bits", "batch_size", "image_indices",
                                     "merge_positions", "merge_strategy")},
        "route_fingerprint": task["plan"]["route_fingerprint"],
        "config_fingerprint": task["plan"]["config_fingerprint"],
        "thread_count": metadata["thread_count"], "source_revision": metadata["source_revision"],
        "worker_sha256": metadata["worker_sha256"][task["network"]], "wall_s": wall_s,
        "start_time": entry["start_time"], "finish_time": now(), "exit_code": entry["exit_code"],
        **dict.fromkeys(("forward_s", "avg_forward_s", "peak_rss_mb", "peak_rss_kib", "preparation_s",
                          "key_loading_s", "encryption_s", "decryption_s", "forward_key_loading_s")),
    }
    try:
        if entry["exit_code"] != 0:
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 8192))
                last = stream.read().decode(errors="replace").strip().splitlines()
            tail = last[-1] if last else ""
            if "No space left on device" in "\n".join(last) or shutil.disk_usage(directory).free <= 0:
                raise GlobalFailure("worker hit disk exhaustion")
            raise RouteFailure(f"worker exit {entry['exit_code']}: {tail}")
        peak_text, elapsed = (attempt / "gnu-time.csv").read_text().strip().split(",")
        peak = int(peak_text)
        reread.update(peak_rss_kib=peak, peak_rss_mb=peak * 1024 / 1e6, gnu_elapsed_s=float(elapsed))
        reread.update(check_metrics(task, attempt / "output/metrics.csv", peak, wall_s))
        ops = table(attempt / "output/ops.csv")
        expect_trace(task, ops, log.read_text(errors="replace") if task["network"] == "lenet5" else "")
        reread["forward_key_loading_s"] = sum(float(r["seconds"]) for r in ops if r["op"] == "keys")
        correctness = check_outputs(task, attempt / "output/logits.csv", labels, reference)
        reread["correctness"] = correctness
        if correctness["status"] != "passed":
            raise RouteFailure("predictions disagree with the available same-run bits=0 reference")
        reread["status"] = "success"
    except (RouteFailure, FileNotFoundError, KeyError, ValueError, csv.Error) as error:
        reread.setdefault("correctness", {"status": "not_verified"})
        reread.update(status="failed", error_message=str(error))
    json_write(directory / "correctness" / task["network"] / f"{task['route_id']}.{attempt_name}.json",
               reread["correctness"])
    json_write(result, reread)
    entry.update(status=reread["status"], finish_time=reread["finish_time"], worker_pid=None,
                 error_message=reread.get("error_message"))
    return reread


def record_interruption(directory, state, *, error):
    for row in state["routes"]:
        if row["status"] == "running":
            row.update(status="interrupted", finish_time=now(), error_message=error, worker_pid=None)
    state.update(overall_status="aborted", finish_time=now(), current_route=None, error_message=error)
    persist(directory, state)


def queue(args):
    directory = under_output(args.directory)
    lock_paths = (OUTPUT / ".queue.lock", directory / "queue/.run.lock")
    with locked(lock_paths[0]) as root_lock, locked(lock_paths[1]) as run_lock:
        state = json_read(directory / "queue/queue_status.json")
        metadata = json_read(directory / "metadata/experiment_config.json")
        tasks = json_read(directory / "queue/route_manifest.json")
        if args.retry_failed and not args.resume:
            raise GlobalFailure("--retry-failed requires --resume")
        if not args.resume and state["overall_status"] != "pending":
            raise GlobalFailure("run has already been started; use --resume to continue")
        active_experiments()
        verify_run(directory, metadata, tasks, state)
        labels = label_sets(metadata["paths"])
        reference = {model: {} for model in MODELS}
        for task, entry in zip(tasks, state["routes"]):
            record = read_measurement(directory, entry)
            if entry["status"] in {"running", "interrupted"}:
                if record and record["status"] in {"success", "failed"}:
                    entry.update(status=record["status"], finish_time=record["finish_time"],
                                 exit_code=record["exit_code"], error_message=record.get("error_message"))
                else:
                    entry.update(status="interrupted", finish_time=now(),
                                 error_message="previous queue did not finish this attempt", worker_pid=None)
            if entry["status"] == "success":
                if record is None or record["status"] != "success":
                    raise GlobalFailure(f"successful attempt has no valid record: {entry['route_id']}")
                if task["bits"] == 0:
                    reference[task["network"]].update({r["image"]: r for r in record["correctness"]["images"]})
        state.update(queue_pid=os.getpid(), start_time=state["start_time"] or now(), finish_time=None,
                     current_route=None, overall_status="running", error_message=None)
        persist(directory, state)
        print(f"QUEUE_STARTED pid={os.getpid()} {directory}", flush=True)
        signal.signal(signal.SIGTERM, interrupted)
        try:
            for task, entry in zip(tasks, state["routes"]):
                status = entry["status"]
                if status not in {"pending", "interrupted"} and not (status == "failed" and args.retry_failed):
                    continue
                result = measure(directory, entry, task, metadata, labels[task["network"]],
                                 reference[task["network"]], state, (root_lock, run_lock))
                if result["status"] == "success" and task["bits"] == 0:
                    reference[task["network"]].update({r["image"]: r for r in result["correctness"]["images"]})
                state["current_route"] = None
                persist(directory, state)
                print(f"{result['status'].upper()} {task['route_id']} forward_s={result['forward_s']} "
                      f"peak_rss_kib={result['peak_rss_kib']} {result.get('error_message') or ''}", flush=True)
        except KeyboardInterrupt:
            record_interruption(directory, state, error="queue interrupted")
            raise
        except Exception as error:
            record_interruption(directory, state, error=str(error))
            raise
        state.update(overall_status="completed_with_failures" if state["failed_routes"] else "completed",
                     finish_time=now(), current_route=None)
        persist(directory, state)
        print(f"QUEUE_FINISHED success={state['success_routes']} failed={state['failed_routes']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare", help="dry-run and persist a manifest without running inference")
    for flag in ("build", "cifar", "mnist", "mnist-labels", "resnet20-keys", "vgg11-keys"):
        prepare.add_argument("--" + flag, type=Path, required=True)
    prepare.add_argument("--first", type=int, default=0)
    run = commands.add_parser("run", help="start or resume an already prepared benchmark directory")
    run.add_argument("directory", type=Path)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            configure(args)
        else:
            queue(args)
    except (GlobalFailure, OSError, subprocess.SubprocessError, ValueError) as error:
        print(f"ABORTED: {error}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
