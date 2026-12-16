import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from schedule import routes, profiles, estimate, choose, execute


class Chapter3(unittest.TestCase):
    def test_peak_after_channel_expansion(self):
        self.assertEqual([s["stride"] for s in routes("vgg11")[15]["merges"]],
                         [8192, 4096, 2048, 1024])

    def test_component_costs(self):
        r = routes("resnet20")[3]
        self.assertEqual(estimate(r,[7,3,5],[(0,1),(2,4)]),4*7+2*3+5+2*1+2*2+4)

    def test_full_measurements_and_exact_cover(self):
        data = [dict(model="resnet20",bits=b,images=n,forward_s=s,wall_s=100,peak_kib=m)
                for b,n,s,m in [(0,1,7,3),(1,2,7,6),(1,2,9,5),(3,4,10,11)]]
        candidates = profiles("resnet20", data)
        plan = choose(candidates,7,12,1)
        self.assertEqual((plan["predicted_forward_s"],plan["predicted_peak_kib"]),(25,11))
        self.assertEqual(sorted(r["images"] for r in plan["batches"]),[1,2,4])
        plan = choose(candidates,7,12,2)
        self.assertEqual((plan["predicted_forward_s"],plan["predicted_peak_kib"]),(31,6))
        with self.assertRaises(ValueError):
            choose(candidates[1:],3,20,0)
        self.assertEqual(choose([],0,0,0)["batches"],[])

    def test_legacy_wall_time_requires_explicit_selection(self):
        legacy = [dict(model="vgg11",bits=0,images=1,wall_s=9,peak_kib=11)]
        with self.assertRaisesRegex(ValueError, "forward_s"):
            profiles("vgg11", legacy)
        plan = choose(profiles("vgg11", legacy, "wall_s"), 2, 11, 0, "wall_s")
        self.assertEqual(plan["predicted_wall_s"], 18)
        self.assertEqual(plan["time_field"], "wall_s")

    def test_worker_forward_metrics_are_saved_with_batch(self):
        def stub_worker(command, **_):
            result = Path(command[-3])
            result.mkdir()
            (result / "metrics.csv").write_text("images,forward_s\n2,3.5\n")
            (result / "logits.csv").write_text(
                "image,prediction," + ",".join(f"logit{i}" for i in range(10)) + "\n" +
                "9,0,1,0,0,0,0,0,0,0,0,0\n10,1,0,1,0,0,0,0,0,0,0,0\n"
            )
            Path(command[command.index("-o") + 1]).write_text("48\n")

        args = SimpleNamespace(model="vgg11", build=Path("build"), root=Path("root"),
                               cifar=Path("dataset"), keys=Path("keys"))
        with TemporaryDirectory() as directory, patch("schedule.subprocess.run", side_effect=stub_worker), \
                patch("schedule.time.monotonic", side_effect=[10, 15]):
            trial, result = execute(args, routes("vgg11")[1], 9, Path(directory))
            self.assertEqual((result["forward_s"], result["avg_forward_s"], result["wall_s"], result["peak_kib"]),
                             (3.5, 1.75, 5, 48))
            self.assertTrue((trial / "measurement.json").is_file())

if __name__ == "__main__":
    unittest.main()

