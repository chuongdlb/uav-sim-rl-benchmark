import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emit_r93_tables as e


class T(unittest.TestCase):
    def test_sign_flip_all_positive_ten(self):
        self.assertAlmostEqual(e.sign_flip([1.0] * 10), 2 / 1024)

    def test_sign_flip_zero(self):
        self.assertEqual(e.sign_flip([0.0] * 10), 1.0)

    def test_pas_rows_format(self):
        t = {"pas": {"dev": {"hover": 0.0044, "dash": 0.0602, "turn": 0.0535}}}
        self.assertIn("0.060", e.rows_pas(t))

    def test_build_matches_judge(self):
        t = e.build()
        r = {x["scen"]: x for x in t["rowd"]}
        self.assertEqual([k for k, x in r.items() if x["det"]], ["S3"])
        self.assertFalse(t["pas"]["trains"])


if __name__ == "__main__":
    unittest.main()
