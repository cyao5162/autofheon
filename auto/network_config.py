"""Network geometry and the canonical packed-route catalogue."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType


CONFIG_PATH = Path(__file__).with_name("network_config.json")
SCHEMA_VERSION = 2
IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


@dataclass(frozen=True)
class StageSpec:
    id: str
    peak_slots: int
    output_slots: int
    merge_allowed: bool


@dataclass(frozen=True)
class MergeOperation:
    id: str
    after: str
    bits: int
    fanin: int


@dataclass(frozen=True)
class NetworkSpec:
    id: str
    slots: int
    input_kind: str
    class_count: int
    key_mode: str
    stages: tuple[StageSpec, ...]
    standalone_merges: tuple[MergeOperation, ...]
    fingerprint: str


class RouteError(ValueError):
    """A route violates the geometry contract for its network."""


def fingerprint(value):
    canonical = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def _unique_fields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate configuration field: {name}")
        result[name] = value
    return result


def _require_fields(value, names, where):
    expected = set(names.split())
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be an object")
    missing = expected - value.keys()
    unexpected = value.keys() - expected
    if missing or unexpected:
        raise ValueError(f"{where}: missing fields {sorted(missing)}, unexpected fields {sorted(unexpected)}")


def _is_power_of_two(value):
    return type(value) is int and value > 0 and value & (value - 1) == 0


def _is_identifier(value):
    return isinstance(value, str) and IDENTIFIER.fullmatch(value) is not None


def _parse_network(raw):
    _require_fields(raw, "id slots input_kind class_count key_mode stages standalone_merges", "network")
    name, slots, classes = raw["id"], raw["slots"], raw["class_count"]
    if not _is_identifier(name):
        raise ValueError(f"invalid network ID: {name!r}")
    if not _is_power_of_two(slots) or slots > 2**31 - 1:
        raise ValueError(f"{name}: slot count must be a positive power of two in int range")
    if type(classes) is not int or not 0 < classes <= slots:
        raise ValueError(f"{name}: invalid class count")
    if raw["input_kind"] not in ("cifar10", "mnist") or raw["key_mode"] not in ("serialized", "private"):
        raise ValueError(f"{name}: invalid input kind or key mode")
    if not isinstance(raw["stages"], list) or not raw["stages"]:
        raise ValueError(f"{name}: stages must be a nonempty list")
    stages = []
    seen = set()
    previous_output = 0
    for entry in raw["stages"]:
        _require_fields(entry, "id peak_slots output_slots merge_allowed", f"{name} stage")
        stage = StageSpec(**entry)
        if not _is_identifier(stage.id) or stage.id in seen:
            raise ValueError(f"{name}: invalid or duplicate stage ID: {stage.id!r}")
        seen.add(stage.id)
        if (type(stage.peak_slots) is not int or type(stage.output_slots) is not int
                or not 0 < stage.output_slots <= stage.peak_slots <= slots
                or previous_output > stage.peak_slots):
            raise ValueError(f"{name}/{stage.id}: invalid stage peak, input or output slots")
        if type(stage.merge_allowed) is not bool:
            raise ValueError(f"{name}/{stage.id}: merge_allowed must be a boolean")
        stages.append(stage)
        previous_output = stage.output_slots
    if stages[-1].merge_allowed or stages[-1].output_slots != classes:
        raise ValueError(f"{name}: final stage must output the class count and cannot merge")
    if not isinstance(raw["standalone_merges"], list):
        raise ValueError(f"{name}: standalone_merges must be a list")
    standalone = []
    allowed = {stage.id for stage in stages if stage.merge_allowed}
    identifiers = {f"{stage}_pair" for stage in allowed}
    flags = set()
    for entry in raw["standalone_merges"]:
        _require_fields(entry, "id after bits fanin", f"{name} standalone merge")
        op = MergeOperation(**entry)
        if not _is_identifier(op.id) or op.id in identifiers:
            raise ValueError(f"{name}: invalid or duplicate operation ID: {op.id!r}")
        if not isinstance(op.after, str) or op.after not in allowed:
            raise ValueError(f"{name}/{op.id}: unknown merge boundary")
        if (not _is_power_of_two(op.bits) or not 1 << len(allowed) <= op.bits <= 2**30
                or op.bits in flags):
            raise ValueError(f"{name}/{op.id}: operation flag overlaps another route")
        if name != "lenet5" or op.after != "pool1" or type(op.fanin) is not int or op.fanin != 4:
            raise ValueError(f"{name}/{op.id}: unsupported standalone merge for this backend")
        flags.add(op.bits)
        identifiers.add(op.id)
        standalone.append(op)
    digest = fingerprint({"schema_version": SCHEMA_VERSION, "network": raw})
    return NetworkSpec(name, slots, raw["input_kind"], classes, raw["key_mode"], tuple(stages), tuple(standalone), digest)


def load_config(path=CONFIG_PATH):
    with Path(path).open(encoding="utf-8") as file:
        document = json.load(file, object_pairs_hook=_unique_fields)
    _require_fields(document, "schema_version networks", "configuration")
    version = document["schema_version"]
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"unsupported configuration schema: {version!r}")
    if not isinstance(document["networks"], list) or not document["networks"]:
        raise ValueError("networks must be a nonempty list")
    networks = {}
    for raw in document["networks"]:
        spec = _parse_network(raw)
        if spec.id in networks:
            raise ValueError(f"duplicate network ID: {spec.id}")
        networks[spec.id] = spec
    return MappingProxyType(networks), fingerprint(document)


def _boundaries(spec):
    return [i for i, stage in enumerate(spec.stages) if stage.merge_allowed]


def _operations(spec, bits):
    boundaries = _boundaries(spec)
    if type(bits) is not int or bits < 0:
        raise RouteError(f"{spec.id}: route bits out of range: {bits!r}")
    for merge in spec.standalone_merges:
        if bits == merge.bits:
            cut = next(i for i in boundaries if spec.stages[i].id == merge.after)
            return merge.id, [(cut, merge)]
        if bits & merge.bits:
            raise RouteError(f"{spec.id}: {merge.id} is a standalone merge operation")
    if not 0 <= bits < 1 << len(boundaries):
        raise RouteError(f"{spec.id}: route bits out of range: {bits!r}")
    selected = []
    for bit, stage in enumerate(boundaries):
        flag = 1 << bit
        if bits & flag:
            after = spec.stages[stage].id
            selected.append((stage, MergeOperation(f"{after}_pair", after, flag, 2)))
    return f"{spec.id}_bits_{bits}", selected


def _segments(spec, selected):
    ends = [stage for stage, _ in selected[1:]] + [len(spec.stages) - 1]
    for (cut, operation), end in zip(selected, ends):
        live = spec.stages[cut].output_slots
        peak = max(live, *(stage.peak_slots for stage in spec.stages[cut + 1:end + 1]))
        yield cut, (peak, operation)


def _check_layout(spec, count, stride, required, where):
    if not _is_power_of_two(stride):
        raise RouteError(f"{where}: stride must be a positive power of two")
    if type(count) is not int or count <= 0 or count > spec.slots // stride:
        raise RouteError(f"{where}: slot capacity exceeded by count {count} and stride {stride}")
    if required > stride:
        raise RouteError(f"{where}: stage peak {required} exceeds stride {stride}")


def _check_output(spec, count, stride):
    if (count - 1) * stride + spec.class_count > spec.slots:
        raise RouteError(f"{spec.id}: classifier output exceeds slot capacity")


def validate_route(spec, route):
    """Check a complete plan against the network, including its identity and digest."""
    if route["model"] != spec.id or route["config_fingerprint"] != spec.fingerprint:
        raise RouteError(f"{spec.id}: configuration fingerprint or model mismatch")
    route_id, selected = _operations(spec, route["bits"])
    if route["route_id"] != route_id:
        raise RouteError(f"{spec.id}: route identity mismatch")
    segments = dict(_segments(spec, selected))
    merges = route["merges"]
    if [step["stage_index"] for step in merges] != list(segments):
        raise RouteError(f"{spec.id}: unknown, missing or unordered merge boundaries")
    layouts = route["phase_layouts"]
    if len(layouts) != len(spec.stages):
        raise RouteError(f"{spec.id}: wrong number of stage layouts")
    by_stage = {step["stage_index"]: step for step in merges}
    count, stride = 1, spec.slots
    for i, (stage, layout) in enumerate(zip(spec.stages, layouts)):
        where = f"{spec.id}/{stage.id}"
        _check_layout(spec, layout["count"], layout["stride"], stage.peak_slots, where)
        if layout != {"stage_index": i, "count": count, "stride": stride}:
            raise RouteError(f"{where}: stage layout does not follow the preceding boundary")
        if i not in by_stage:
            continue
        step = by_stage[i]
        if step["after"] != stage.id:
            raise RouteError(f"{where}: unknown merge boundary {step['after']!r}")
        if (step["old_count"], step["old_stride"]) != (count, stride):
            raise RouteError(f"{where}: merge source layout mismatch")
        new_count, new_stride = step["count"], step["stride"]
        peak, operation = segments[i]
        if step["operation"] != operation.id or type(step["fanin"]) is not int or step["fanin"] != operation.fanin:
            raise RouteError(f"{where}: incompatible merge operation or fanin")
        if new_count != operation.fanin * count:
            raise RouteError(f"{where}: merge concurrency must match fanin {operation.fanin}")
        if type(new_stride) is int and new_stride > stride:
            raise RouteError(f"{where}: merge would expand stride from {stride} to {new_stride}")
        _check_layout(spec, new_count, new_stride, peak, where)
        if new_stride != 1 << (peak - 1).bit_length():
            raise RouteError(f"{where}: stride is not the tight power of two for peak {peak}")
        if step["output_slots"] != stage.output_slots or step["peak"] != peak:
            raise RouteError(f"{where}: incorrect output or segment peak")
        count, stride = new_count, new_stride
    images = route["images"]
    if type(images) is not int or images != count or any(images % row["count"] for row in layouts):
        raise RouteError(f"{spec.id}: stage layouts do not cover the complete batch")
    _check_output(spec, count, stride)
    content = {key: value for key, value in route.items() if key != "route_fingerprint"}
    if fingerprint(content) != route["route_fingerprint"]:
        raise RouteError(f"{spec.id}: route fingerprint mismatch")


def route_for_bits(spec, bits):
    route_id, selected = _operations(spec, bits)
    segments = dict(_segments(spec, selected))
    count, stride = 1, spec.slots
    layouts, merges = [], []
    for i, stage in enumerate(spec.stages):
        layouts.append(dict(stage_index=i, count=count, stride=stride))
        if i in segments:
            peak, operation = segments[i]
            new_stride = 1 << (peak - 1).bit_length()
            new_count = operation.fanin * count
            merges.append(dict(after=stage.id, operation=operation.id, fanin=operation.fanin,
                               stage_index=i, old_count=count, old_stride=stride, count=new_count,
                               stride=new_stride, peak=peak, output_slots=stage.output_slots))
            count, stride = new_count, new_stride
    route = dict(model=spec.id, route_id=route_id, bits=bits, images=count, config_fingerprint=spec.fingerprint,
                 phase_layouts=layouts, merges=merges)
    route["route_fingerprint"] = fingerprint(route)
    validate_route(spec, route)
    return route


def routes_for(spec):
    accepted, rejected = {}, {}
    candidates = [*range(1 << len(_boundaries(spec))), *(op.bits for op in spec.standalone_merges)]
    for bits in candidates:
        try:
            accepted[bits] = route_for_bits(spec, bits)
        except RouteError as error:
            rejected[bits] = str(error)
    return accepted, rejected
