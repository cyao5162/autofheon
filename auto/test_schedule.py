import unittest
from schedule import routes, profiles, estimate, choose


class Chapter3(unittest.TestCase):
    def test_peak_after_channel_expansion(self):
        self.assertEqual([s["stride"] for s in routes("vgg11")[15]["merges"]],
                         [8192, 4096, 2048, 1024])

    def test_component_costs(self):
        r = routes("resnet20")[3]
        self.assertEqual(estimate(r,[7,3,5],[(0,1),(2,4)]),4*7+2*3+5+2*1+2*2+4)

    def test_full_measurements_and_exact_cover(self):
        data = [dict(model="resnet20",bits=b,images=n,wall_s=s,peak_kib=m)
                for b,n,s,m in [(0,1,7,3),(1,2,7,6),(1,2,9,5),(3,4,10,11)]]
        candidates = profiles("resnet20", data)
        plan = choose(candidates,7,12,1)
        self.assertEqual((plan["predicted_wall_s"],plan["predicted_peak_kib"]),(25,11))
        self.assertEqual(sorted(r["images"] for r in plan["batches"]),[1,2,4])
        plan = choose(candidates,7,12,2)
        self.assertEqual((plan["predicted_wall_s"],plan["predicted_peak_kib"]),(31,6))
        with self.assertRaises(ValueError):
            choose(candidates[1:],3,20,0)
        self.assertEqual(choose([],0,0,0)["batches"],[])

if __name__ == "__main__":
    unittest.main()

