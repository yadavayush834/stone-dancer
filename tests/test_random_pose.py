import unittest

import numpy as np

from dancer.figure import BONES, KEYPOINTS, POSES, joints
from dancer.random_pose import LEG_PAIRS, LIMBS, LEGS, bend, believable, mirror, random_pose, reach


class RandomPoseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.poses = [random_pose(np.random.default_rng(s)) for s in range(300)]

    def test_poses_are_complete_and_believable(self):
        for p in self.poses:
            self.assertEqual(set(p), set(BONES) | {"shoulders", "hips"})
            self.assertTrue(all(abs(np.linalg.norm(v) - 1) < 1e-9 for v in p.values()))
            self.assertTrue(all(bend(p[a], p[b]) <= 150 for a, b in LIMBS + LEG_PAIRS))
            self.assertGreater(p["torso"][2], 0.7)

    def test_poses_copied_from_statues_count_as_believable(self):
        for name in ("a3", "a4", "c3", "c4"):
            self.assertTrue(believable(POSES[name]), name)

    def test_mirror(self):
        for p in self.poses[:50]:
            m = mirror(p)
            for name, v in mirror(m).items():
                np.testing.assert_allclose(v, p[name])
            a, b = joints(p), joints(m)
            for side, other in ("lr", "rl"):
                np.testing.assert_allclose(a[f"front_hand_{side}"] * [-1, 1, 1], b[f"front_hand_{other}"], atol=1e-9)

    def test_poses_differ(self):
        hands = np.array([joints(p)["front_hand_l"] for p in self.poses])
        self.assertTrue((hands.std(0) > 0.1).all(), hands.std(0))
        lifted = sum(abs(joints(p)["shin_l"][2] - joints(p)["shin_r"][2]) > 0.15 for p in self.poses)
        self.assertGreater(lifted, 60)
        self.assertEqual(len(LEGS), 7)

    def test_arm_reaches_its_target(self):
        shoulder, target = np.array([.2, 0, .5]), np.array([-.05, -.2, .35])
        upper, fore = reach(shoulder, target, np.array([1., 0, -1]), "r")
        np.testing.assert_allclose([np.linalg.norm(upper), np.linalg.norm(fore)], 1)
        np.testing.assert_allclose(shoulder + .27 * upper + .24 * fore, target, atol=1e-9)

    def test_many_hands_in_front_of_the_body_and_free_back_arms(self):
        folded, back = 0, []
        for p in self.poses:
            at = joints(p)
            folded += any(abs(at[f"front_fore_{s}"][0] - at["torso"][0]) < .16 and at[f"front_fore_{s}"][1] < 0
                          and at["pelvis"][2] < at[f"front_fore_{s}"][2] < at["head"][2] for s in "lr")
            back.append(at["back_fore_l"] - at["shoulder_back_l"])
        self.assertGreater(folded, 90)
        self.assertTrue((np.std(back, 0)[[0, 2]] > .1).all(), np.std(back, 0))

    def test_test_bronzes_are_not_used(self):
        import dancer.random_pose as module
        self.assertFalse(hasattr(module, "POSES"))

    def test_same_seed_same_pose(self):
        a, b = (random_pose(np.random.default_rng(5)) for _ in range(2))
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])

    def test_keypoints_are_real_joints(self):
        at = joints(self.poses[0])
        names = [name for name, _ in KEYPOINTS]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(all(name in at for name in names))


if __name__ == "__main__":
    unittest.main()
