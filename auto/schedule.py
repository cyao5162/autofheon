"""Chapter 3 route enumeration, calibration, exact-cover batch selection and execution."""
import argparse
import csv
import json
import math
import statistics
import sys
import subprocess
import tempfile
import time
from pathlib import Path

from network_config import load_config, routes_for

HERE = Path(__file__).resolve().parent
NETWORKS, _ = load_config()


def _legacy_routes(catalogue):
    return {
        bits: dict(bits=bits, images=plan["images"], merges=[
            {key: step[key] for key in ("after", "stage_index", "count", "stride", "peak")}
            for step in plan["merges"]
        ])
        for bits, plan in catalogue.items()
    }


def routes(model):
    catalogue, _ = routes_for(NETWORKS[model])
    return _legacy_routes(catalogue)


def estimate(route, stage_seconds, merge_costs):
    """One ciphertext's stage cost, per-input compression, per-output alignment/merge.
    Merge costs are ordered along this route. First-merge isolation belongs to merge.
    """
    if len(merge_costs) != len(route["merges"]):
        raise ValueError("one pair of compression/merge costs is needed per cut")
    times = [*stage_seconds, *(x for pair in merge_costs for x in pair)]
    if any(not math.isfinite(x) or x < 0 for x in times):
        raise ValueError("invalid component timing")
    batch = route["images"]
    points = {s["stage_index"]: (s["count"], costs) for s, costs in zip(route["merges"], merge_costs)}
    k, total = 1, 0.
    for i, seconds in enumerate(stage_seconds):
        total += batch // k * seconds
        if i in points:
            new_k, (compress, merge) = points[i]
            if k > 1:
                total += batch // k * compress
            total += batch // new_k * merge
            k = new_k
    if k != batch:
        raise ValueError("missing stage timings")
    return total


def profiles(model, records, time_field="forward_s"):
    if time_field not in {"forward_s", "wall_s"}:
        raise ValueError(f"unsupported complete-batch time field: {time_field}")
    candidates = routes(model)
    grouped = {}
    for row in records:
        if row["model"] != model:
            continue
        route = candidates[row["bits"]]
        seconds, rss = row.get(time_field), row["peak_kib"]
        if (row["images"] != route["images"] or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds) or seconds <= 0
                or not isinstance(rss, int) or rss <= 0):
            raise ValueError(f"invalid complete-batch measurement for bits={row['bits']}: expected {time_field} and peak_kib")
        grouped.setdefault(row["bits"], []).append((seconds, rss))
    return [dict(**candidates[bits], seconds=statistics.mean(t for t, _ in data),
                 peak_kib=max(m for _, m in data), trials=len(data))
            for bits, data in sorted(grouped.items())]


def choose(candidates, total, memory_kib, reserve_kib, time_field="forward_s"):
    if total < 0 or not 0 <= reserve_kib <= memory_kib:
        raise ValueError("invalid input count, memory budget or reserve")
    usable = [r for r in candidates if r["peak_kib"] <= memory_kib-reserve_kib]
    best = [0.] + [math.inf]*total
    previous = [None]*(total+1)
    for n in range(1, total+1):
        for r in usable:
            b = r["images"]
            if b <= n and best[n-b]+r["seconds"] < best[n]:
                best[n], previous[n] = best[n-b]+r["seconds"], r
    if not math.isfinite(best[total]):
        raise ValueError("no calibrated route combination fits count and memory")
    batches = []
    n = total
    while n:
        r = previous[n]
        batches.append(r)
        n -= r["images"]
    batches.reverse()
    return dict(images=total, time_field=time_field, **{f"predicted_{time_field}": best[total]},
                predicted_peak_kib=max((r["peak_kib"] for r in batches), default=0), batches=batches)


def execute(args, route, first, parent):
    # A fresh worker per batch makes process peak RSS and elapsed-time boundaries identical
    # in calibration and execution. All scratch weights stay private to this invocation.
    trial = Path(tempfile.mkdtemp(prefix=f'{args.model}-b{route["bits"]}-i{first}-', dir=parent))
    cmd = ["/usr/bin/time", "-f", "%M", "-o", str(trial/"rss.kib"),
           str(args.build/(args.model+"_auto")), str(args.root), str(args.cifar), str(args.keys),
           str(trial/"output"), str(route["bits"]), str(first)]
    start = time.monotonic()
    with (trial/"worker.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    elapsed = time.monotonic()-start
    with (trial/"output"/"logits.csv").open() as f:
        rows = list(csv.DictReader(f))
    if [int(row["image"]) for row in rows] != list(range(first, first+route["images"])):
        raise ValueError(f"incomplete classification output in {trial}")
    for row in rows:
        scores = [float(row[f"logit{i}"]) for i in range(10)]
        if not all(map(math.isfinite,scores)) or int(row["prediction"]) != max(range(10), key=scores.__getitem__):
            raise ValueError(f"invalid logits in {trial}")
    with (trial/"output"/"metrics.csv").open() as f:
        metrics, = list(csv.DictReader(f))
    forward = float(metrics["forward_s"])
    peak = int((trial/"rss.kib").read_text())
    if int(metrics["images"]) != len(rows) or not 0 < forward <= elapsed or peak <= 0:
        raise ValueError(f"invalid worker timing or memory measurement in {trial}")
    measurement = dict(model=args.model, bits=route["bits"], images=len(rows), first=first,
                       forward_s=forward, avg_forward_s=forward/len(rows), wall_s=elapsed, peak_kib=peak)
    file = trial/"measurement.tmp"
    file.write_text(json.dumps(measurement)+"\n")
    file.replace(trial/"measurement.json")
    return trial, measurement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["routes", "estimate", "calibrate", "plan", "run"])
    parser.add_argument("model", choices=sorted(NETWORKS))
    parser.add_argument("--bits", type=int, nargs="+", help="selected cut bitmasks, low bit denotes earliest cut")
    parser.add_argument("--contract", action="store_true", help="show full route identities and merge operations with routes")
    parser.add_argument("--components", type=Path, help="JSON with stage_seconds and merge_costs for one route")
    parser.add_argument("--profile", type=Path, default=Path("calibration"))
    parser.add_argument("--time-field", choices=("forward_s", "wall_s"), default="forward_s",
                        help="batch cost for plan/run, wall_s supports legacy calibration data")
    parser.add_argument("--output", type=Path, default=Path("inference"))
    parser.add_argument("--root", type=Path, default=HERE.parent)
    parser.add_argument("--build", type=Path, default=HERE/"build")
    parser.add_argument("--keys", type=Path)
    parser.add_argument("--cifar", type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--images", type=int)
    parser.add_argument("--memory-kib", type=int)
    parser.add_argument("--reserve-kib", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.model == "lenet5" and args.action not in {"routes", "estimate"}:
        parser.error("lenet5 supports only routes and estimate in stage two")
    generated, rejected = routes_for(NETWORKS[args.model])
    catalogue = _legacy_routes(generated)
    if args.first < 0 or args.repeat < 1:
        parser.error("first must be nonnegative and repeat positive")
    selected = list(catalogue) if args.bits is None else args.bits
    for bits in selected:
        if bits not in catalogue:
            parser.error(rejected.get(bits, f"unknown or infeasible route: {bits}"))
    if args.action == "routes":
        displayed = generated if args.contract else catalogue
        result = [displayed[i] for i in selected]
    elif args.action == "estimate":
        if len(selected) != 1 or not args.components:
            parser.error("estimate needs --bits with one route and --components")
        parts = json.loads(args.components.read_text())
        if len(parts["stage_seconds"]) != len(NETWORKS[args.model].stages):
            parser.error("expected one timing per network stage")
        route = catalogue[selected[0]]
        wall = estimate(route, parts["stage_seconds"], parts["merge_costs"])
        result = dict(batch_s=wall, seconds_per_image=wall/route["images"])
    else:
        if args.action in {"calibrate","run"} and (not args.keys or not args.cifar):
            parser.error("worker needs --keys and --cifar")
        if args.action == "calibrate":
            args.profile.mkdir(parents=True,exist_ok=True)
            result = []
            for i in selected:
                for _ in range(args.repeat):
                    _, row = execute(args, catalogue[i], args.first, args.profile)
                    result.append(row)
        else:
            if args.memory_kib is None or args.images is None:
                parser.error("plan/run needs --images and --memory-kib")
            data = [json.loads(p.read_text()) for p in args.profile.glob("*/measurement.json")]
            data = [row for row in data if row["bits"] in selected]
            candidates = profiles(args.model,data,args.time_field)
            result = choose(candidates,args.images,args.memory_kib,args.reserve_kib,args.time_field)
            if args.action == "run":
                args.output.mkdir(parents=True,exist_ok=True)
                first = args.first
                for r in result["batches"]:
                    trial, _ = execute(args,r,first,args.output)
                    first += r["images"]
                    print(f"completed {trial}",file=sys.stderr)
    print(json.dumps(result,indent=2))

if __name__ == "__main__":
    main()

