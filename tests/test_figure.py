import unittest

import numpy as np

from dancer.figure import BONES, POSES, blend, joints, perform


class FigureTests(unittest.TestCase):
    def test_poses_are_complete_directions(self):
        for name, p in POSES.items():
            self.assertEqual(set(p), set(BONES) | {"shoulders", "hips"}, name)
            for v in p.values():
                self.assertAlmostEqual(np.linalg.norm(v), 1)

    def test_bones_never_stretch_while_moving(self):
        for t in np.linspace(0, 1, 11):
            for a in POSES.values():
                for b in POSES.values():
                    at = joints(blend(a, b, t))
                    for bone, (start, length) in BONES.items():
                        self.assertAlmostEqual(np.linalg.norm(at[bone] - at[start]), length)

    def test_blend_starts_and_ends_at_the_poses(self):
        a, b = POSES["a3"], POSES["c3"]
        for t, expected in ((0, a), (1, b)):
            for bone, v in blend(a, b, t).items():
                np.testing.assert_allclose(v, expected[bone], atol=1e-9)

    def test_dance_is_smooth_and_stays_on_the_floor(self):
        frames = perform(["a4", "a3", "c3", "c4"])
        previous = None
        for p, root, _ in frames:
            at = {k: v + root for k, v in joints(p).items()}
            soles = [min(at[f"shin_{s}"][2] - 0.045, at[f"foot_{s}"][2] - 0.025) for s in "lr"]
            self.assertAlmostEqual(min(soles), 0, places=6)
            if previous:
                self.assertLess(max(np.linalg.norm(at[k] - previous[k]) for k in at), 0.16)
            previous = at
        self.assertEqual((frames[0][2], frames[-1][2]), (0.0, 0.0))
        self.assertEqual(max(f[2] for f in frames), 1.0)


if __name__ == "__main__":
    unittest.main()
