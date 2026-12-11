"""Run the route contract tests without loading any CKKS context."""

import argparse
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from network_config import (CONFIG_PATH, RouteError, _check_output, load_config,
                            route_for_bits, routes_for, validate_route)
from schedule import routes


HERE = Path(__file__).resolve().parent
NETWORKS, CATALOG_FINGERPRINT = load_config()
LEGACY_BOUNDARIES = {
    "resnet20": (("layer2_block1", 8192), ("layer3_block1", 4096)),
    "vgg11": (("pool1", 8192), ("pool2", 4096), ("pool3", 2048), ("pool4", 1024)),
}
LEGACY_CLI_SHA256 = {
    "resnet20": "e4cf556f1dfcdef452803c62f39ee129c9d0fa5640e7735413bfef4dda613344",
    "vgg11": "4f3b4e3e6277d34ad6b3042ac07209181c160bf531e3aa03e226a3b9d9bbe336",
}
LENET_LAYOUTS = {
    0: [(1, 4096), (1, 4096), (1, 4096)],
    1: [(1, 4096), (2, 1024), (2, 1024)],
    2: [(1, 4096), (1, 4096), (2, 256)],
    3: [(1, 4096), (2, 1024), (4, 256)],
    4: [(1, 4096), (4, 1024), (4, 1024)],
}


def layout_pairs(plan):
    return [(layout["count"], layout["stride"]) for layout in plan["phase_layouts"]]


class RouteContract(unittest.TestCase):
    probe = None
    legacy_lenet = None
    worker = None
    generated = None

    def test_legacy_routes_and_layouts(self):
        for model, boundaries in LEGACY_BOUNDARIES.items():
            catalogue = routes(model)
            self.assertEqual(list(catalogue), list(range(1 << len(boundaries))))
            for bits, actual in catalogue.items():
                with self.subTest(model=model, bits=bits):
                    count, stride = 1, 16384
                    phases, merges = [], []
                    for stage, (name, packed) in enumerate(boundaries):
                        phases.append((count, stride))
                        if bits & (1 << stage):
                            count, stride = 2 * count, packed
                            merges.append(dict(after=name, stage_index=stage, count=count,
                                               stride=stride, peak=packed))
                    phases.append((count, stride))
                    self.assertEqual(actual, dict(bits=bits, images=count, merges=merges))
                    self.assertEqual(layout_pairs(route_for_bits(NETWORKS[model], bits)), phases)

    def test_legacy_cli_baselines(self):
        for model, digest in LEGACY_CLI_SHA256.items():
            with self.subTest(model=model):
                output = subprocess.check_output([sys.executable, "-B", str(HERE / "schedule.py"), "routes", model])
                # The baseline was captured on Linux. Keep the format check portable.
                self.assertEqual(hashlib.sha256(output.replace(b"\r\n", b"\n")).hexdigest(), digest)

    def test_lenet_five_layouts(self):
        plans, rejected = routes_for(NETWORKS["lenet5"])
        self.assertFalse(rejected)
        self.assertEqual({bits: layout_pairs(plan) for bits, plan in plans.items()}, LENET_LAYOUTS)
        self.assertEqual([step["after"] for step in plans[3]["merges"]], ["pool1", "pool2"])
        self.assertEqual([step["output_slots"] for step in plans[3]["merges"]], [864, 256])
        direct = plans[4]
        self.assertEqual(direct["route_id"], "pool1_direct4")
        self.assertEqual(direct["merges"], [dict(after="pool1", operation="pool1_direct4", fanin=4,
                                                stage_index=0, old_count=1, old_stride=4096,
                                                count=4, stride=1024, peak=1024, output_slots=864)])
        for bits in (5, 6, 7):
            with self.assertRaisesRegex(RouteError, "standalone"):
                route_for_bits(NETWORKS["lenet5"], bits)

    def test_skip_intermediate_vgg_boundaries(self):
        plan = route_for_bits(NETWORKS["vgg11"], 9)
        self.assertEqual(layout_pairs(plan), [(1, 16384), (2, 8192), (2, 8192), (2, 8192), (4, 1024)])
        self.assertEqual([m["after"] for m in plan["merges"]], ["pool1", "pool4"])
        self.assertEqual([m["peak"] for m in plan["merges"]], [8192, 1024])

    def test_all_routes_fit_phase_and_classifier_capacity(self):
        count = 0
        for spec in NETWORKS.values():
            plans, rejected = routes_for(spec)
            self.assertFalse(rejected)
            for bits, plan in plans.items():
                with self.subTest(model=spec.id, bits=bits):
                    for stage, layout in zip(spec.stages, plan["phase_layouts"]):
                        self.assertLessEqual(stage.peak_slots, layout["stride"])
                        self.assertLessEqual(layout["count"] * layout["stride"], spec.slots)
                        self.assertEqual(plan["images"] % layout["count"], 0)
                    last = plan["phase_layouts"][-1]
                    self.assertLessEqual((plan["images"] - 1) * last["stride"] + spec.class_count, spec.slots)
                    count += 1
        self.assertEqual(count, 25)

    def test_cpp_all_routes_match_field_for_field(self):
        self.assertIsNotNone(self.probe, "supply --probe or run CTest")
        digest = subprocess.check_output([self.probe, "--catalog-fingerprint"], text=True).strip()
        self.assertEqual(digest, CATALOG_FINGERPRINT)
        count = 0
        for spec in NETWORKS.values():
            for bits, expected in routes_for(spec)[0].items():
                with self.subTest(model=spec.id, bits=bits):
                    actual = json.loads(subprocess.check_output([self.probe, spec.id, str(bits)], text=True))
                    self.assertEqual(actual, expected)
                    validate_route(spec, actual)
                    count += 1
        self.assertEqual(count, 25)

    def test_cpp_rejects_unknown_models_and_bits(self):
        self.assertIsNotNone(self.probe, "supply --probe or run CTest")
        for model, bits in (("lenet5", "5"), ("vgg11", "-1"), ("resnet20", "1x"), ("missing", "0")):
            with self.subTest(model=model, bits=bits):
                result = subprocess.run([self.probe, model, bits], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertTrue(result.stderr.strip())

    def test_lenet_legacy_plan_parser_only(self):
        self.assertIsNotNone(self.legacy_lenet, "supply --legacy-lenet or run CTest")
        for bits in range(4):
            expected = LENET_LAYOUTS[bits]
            with self.subTest(bits=bits):
                plan = route_for_bits(NETWORKS["lenet5"], bits)
                text = "".join("{after} {count} {stride}\n".format(**m) for m in plan["merges"])
                output = subprocess.run([self.legacy_lenet, "--check-plan", "/dev/stdin"], input=text,
                                        capture_output=True, text=True, check=True).stdout
                self.assertEqual([tuple(map(int, row.split())) for row in output.splitlines()], expected)

    @unittest.skipUnless(sys.platform.startswith("linux"), "LeNet worker is built on Linux")
    def test_production_lenet_plan_lookup(self):
        if self.worker is None:
            self.skipTest("route-probe-only build")
        for bits, expected in LENET_LAYOUTS.items():
            with self.subTest(bits=bits):
                result = subprocess.check_output([self.worker, "--check-plan", str(bits)], text=True)
                self.assertEqual([tuple(map(int, row.split())) for row in result.splitlines()], expected)
        result = subprocess.run([self.worker, "--check-plan", "6"], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)

    def test_lenet_execution_and_dp_remain_unavailable(self):
        for action in ("calibrate", "plan", "run"):
            with self.subTest(action=action):
                result = subprocess.run([sys.executable, "-B", str(HERE / "schedule.py"), action, "lenet5"],
                                        capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("only routes and estimate", result.stderr)

    def test_route_rejections_have_reasons(self):
        spec = NETWORKS["lenet5"]
        for key, value, message in (
            ("stride", 4096, "slot capacity"),
            ("stride", 512, "stage peak"),
            ("stride", 1000, "power of two"),
            ("count", 3, "concurrency must match fanin"),
            ("after", "unknown", "unknown merge boundary"),
        ):
            with self.subTest(key=key, value=value):
                route = route_for_bits(spec, 3)
                route["merges"][0][key] = value
                with self.assertRaisesRegex(RouteError, message):
                    validate_route(spec, route)
        route = route_for_bits(spec, 3)
        route["merges"][1]["stride"] = 2048
        with self.assertRaisesRegex(RouteError, "expand stride"):
            validate_route(spec, route)
        route = route_for_bits(spec, 3)
        route["merges"].reverse()
        with self.assertRaisesRegex(RouteError, "unordered merge boundaries"):
            validate_route(spec, route)
        route = route_for_bits(spec, 3)
        route["images"] = 3
        with self.assertRaisesRegex(RouteError, "complete batch"):
            validate_route(spec, route)
        with self.assertRaisesRegex(RouteError, "bits out of range"):
            route_for_bits(spec, 8)
        with self.assertRaisesRegex(RouteError, "classifier output"):
            _check_output(spec, 4, 4096)

    def test_real_enumeration_rejects_over_capacity_and_expanding_subsets(self):
        document = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        lenet = next(network for network in document["networks"] if network["id"] == "lenet5")
        lenet["stages"][2]["peak_slots"] = 4096
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            networks, _ = load_config(path)
        plans, rejected = routes_for(networks["lenet5"])
        self.assertEqual(list(plans), [0])
        self.assertIn("slot capacity", rejected[1])
        self.assertIn("slot capacity", rejected[2])
        self.assertIn("expand stride", rejected[3])

    def test_configuration_validation(self):
        document = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        missing, duplicate = copy.deepcopy(document), copy.deepcopy(document)
        del missing["networks"][0]["stages"][0]["peak_slots"]
        duplicate["networks"][0]["stages"][1]["id"] = duplicate["networks"][0]["stages"][0]["id"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            for value, message in ((missing, "missing fields"), (duplicate, "duplicate stage ID")):
                with self.subTest(message=message):
                    path.write_text(json.dumps(value), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        load_config(path)
            path.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate configuration field"):
                load_config(path)

    def test_fingerprint_rejects_changed_config_or_table(self):
        self.assertIsNotNone(self.generated, "supply --generated or run CTest")
        cmd = [sys.executable, "-B", str(HERE / "generate_network_routes.py")]
        subprocess.run([*cmd, "--output", self.generated, "--check"], check=True)
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            header = Path(directory) / "table.h"
            document = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            next(n for n in document["networks"] if n["id"] == "lenet5")["stages"][0]["peak_slots"] = 3457
            config.write_text(json.dumps(document), encoding="utf-8")
            header.write_bytes(self.generated.read_bytes())
            changed = [*cmd, "--config", str(config), "--output", str(header)]
            result = subprocess.run([*changed, "--check"], capture_output=True, text=True)
            self.assertIn("stale", result.stderr)
            self.assertNotEqual(result.returncode, 0)
            subprocess.run(changed, check=True)
            subprocess.run([*changed, "--check"], check=True)
            header.write_bytes(header.read_bytes() + b"// stale\n")
            result = subprocess.run([*changed, "--check"], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("stale", result.stderr)
            changed_networks, _ = load_config(config)
            with self.assertRaisesRegex(RouteError, "configuration fingerprint"):
                validate_route(changed_networks["lenet5"], route_for_bits(NETWORKS["lenet5"], 3))
        spec = NETWORKS["lenet5"]
        route = route_for_bits(spec, 3)
        route["route_fingerprint"] = "0" * 64
        with self.assertRaisesRegex(RouteError, "route fingerprint"):
            validate_route(spec, route)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--legacy-lenet", type=Path, required=True)
    parser.add_argument("--worker", type=Path)
    options, unittest_args = parser.parse_known_args()
    RouteContract.probe = options.probe.resolve()
    RouteContract.generated = options.generated.resolve()
    RouteContract.legacy_lenet = options.legacy_lenet.resolve()
    RouteContract.worker = options.worker.resolve() if options.worker else None
    unittest.main(argv=[sys.argv[0], *unittest_args])
