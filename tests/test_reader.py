import unittest

import torch

from reader.data import JOINTS, MIRRORED, SIZE, disguise, move
from reader.model import PoseReader, find_joints, loss_function, target_maps


class ReaderTests(unittest.TestCase):
    def test_mirroring_swaps_sides_and_undoes_itself(self):
        self.assertEqual(JOINTS[MIRRORED[JOINTS.index("back_fore_l")]], "back_fore_r")
        self.assertEqual(MIRRORED[JOINTS.index("head")], JOINTS.index("head"))
        self.assertEqual([MIRRORED[i] for i in MIRRORED], list(range(len(JOINTS))))

    def test_joints_move_with_the_picture(self):
        """Paint a dot on one joint per picture; it must still be on that joint afterwards."""
        n = len(JOINTS)
        generator = torch.Generator().manual_seed(3)
        joints = torch.rand(n, n, 3, generator=generator) - .5
        c = (torch.arange(SIZE) + .5) / SIZE * 2 - 1
        own = joints[torch.arange(n), torch.arange(n), :2]
        dots = torch.exp(-((c[None, None] - own[:, None, None, 0].expand(n, SIZE, 1)) ** 2
                           + (c[None, :, None] - own[:, None, None, 1].expand(n, SIZE, 1)) ** 2) / .0008)
        moved, places = move(dots[:, None], joints, generator)
        mirrored = 0
        for i in range(n):
            flat = int(moved[i, 0].argmax())
            dot = torch.stack([c[flat % SIZE], c[flat // SIZE]])
            gaps = [float((places[i, j, :2] - dot).norm()) for j in (i, MIRRORED[i])]
            self.assertLess(min(gaps), .03, JOINTS[i])
            mirrored += gaps[1] < gaps[0]
        self.assertTrue(3 < mirrored < n - 3)

    def test_maps_give_back_the_joint_position(self):
        places = torch.rand(4, len(JOINTS), 2) * 1.6 - .8
        found, sure = find_joints(torch.log(target_maps(places) + 1e-9))
        self.assertLess(float((found - places).abs().max()), .01)
        self.assertGreater(float(sure.min()), .9)

    def test_disguise_keeps_a_valid_picture(self):
        images = disguise(torch.rand(6, 3, SIZE, SIZE))
        self.assertEqual(images.shape, (6, 3, SIZE, SIZE))
        self.assertTrue(bool(torch.isfinite(images).all()) and 0 <= float(images.min()) and float(images.max()) <= 1)

    def test_right_answer_has_lower_loss_and_model_learns_from_it(self):
        joints = torch.cat([torch.rand(2, len(JOINTS), 2) - .5, torch.ones(2, len(JOINTS), 1)], 2)
        seen = torch.full((2, len(JOINTS)), 5.0)
        good = loss_function(torch.log(target_maps(joints[..., :2]) + 1e-9), seen, joints)
        bad = loss_function(torch.log(target_maps(-joints[..., :2]) + 1e-9), seen, joints)
        self.assertLess(float(good), float(bad))
        model = PoseReader(pretrained=False)
        maps, seen = model(torch.rand(2, 3, SIZE, SIZE))
        self.assertEqual(maps.shape, (2, len(JOINTS), 64, 64))
        loss_function(maps, seen, joints).backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
