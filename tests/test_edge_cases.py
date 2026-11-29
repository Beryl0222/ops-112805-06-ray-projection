"""边界归属稳定性的补充测试。"""

import unittest

import numpy as np

from tomoline import Grid3D, Projector, RayStatus, Request
from tomoline.evidence import build_evidence, masked_flat_set


def make_projector():
    grid = Grid3D(
        [[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0]],
        revision="edge",
    )
    projector = Projector(grid)
    return grid, projector


class EdgeStabilityTest(unittest.TestCase):
    def test_dead_interval_covering_whole_ray(self):
        grid, projector = make_projector()
        projector.register_rays(
            [
                {
                    "id": "r",
                    "origin": [-1.0, 0.5, 0.5],
                    "raw_direction": [1.0, 0.0, 0.0],
                    "window": [0.0, 8.0],
                    "dead_intervals": [[0.0, 8.0]],
                }
            ]
        )
        projector.register_pose("p", {})
        # 门槛 0：有标称与未屏蔽长度，但证据为 0，mean 无归一化可用。
        req_mean = Request(pose="p", weights=[1.0], mode="mean", coverage_ratio=0.0)
        result = projector.project(req_mean, np.ones(grid.nvoxel))
        ev = result.evidences[0]
        self.assertEqual(ev.status, RayStatus.INSUFFICIENT_COVERAGE)
        self.assertAlmostEqual(ev.nominal_length, 3.0)
        self.assertAlmostEqual(ev.unmasked_length, 3.0)
        self.assertEqual(ev.evidenced_length, 0.0)
        # sum 模式下证据为零仍可交付（读数为 0），伴随没有可写区间。
        req_sum = Request(pose="p", weights=[1.0], mode="sum", coverage_ratio=0.0)
        result_sum = projector.project(req_sum, np.ones(grid.nvoxel))
        self.assertEqual(result_sum.evidences[0].status, RayStatus.DELIVERED)
        self.assertEqual(result_sum.values[0], 0.0)
        gradient = result_sum.adjoint([1.0])
        self.assertTrue(np.all(gradient == 0.0))

    def test_dead_endpoint_exactly_on_voxel_face(self):
        grid, projector = make_projector()
        projector.register_rays(
            [
                {
                    "id": "r",
                    "origin": [-1.0, 0.5, 0.5],
                    "raw_direction": [1.0, 0.0, 0.0],
                    "window": [0.0, 8.0],
                    # 失效终点恰在 x=1 的内面上（t=2）。
                    "dead_intervals": [[1.5, 2.0]],
                }
            ]
        )
        projector.register_pose("p", {})
        req = Request(pose="p", weights=[1.0], mode="sum", coverage_ratio=0.0)
        result = projector.project(req, np.ones(grid.nvoxel))
        ev = result.evidences[0]
        # 体素 0 证据 [1,1.5) 长 0.5；体素 1 从界面 t=2 开始完整。
        by_voxel = {}
        for iv in ev.evidenced_intervals:
            by_voxel.setdefault(iv.voxel, 0.0)
            by_voxel[iv.voxel] += iv.length
        self.assertAlmostEqual(by_voxel[grid.flat_id((0, 0, 0))], 0.5)
        self.assertAlmostEqual(by_voxel[grid.flat_id((1, 0, 0))], 1.0)
        self.assertAlmostEqual(by_voxel[grid.flat_id((2, 0, 0))], 1.0)
        self.assertAlmostEqual(ev.evidenced_length, 2.5)

    def test_mask_removes_entire_support(self):
        grid, projector = make_projector()
        projector.register_rays(
            [
                {
                    "id": "r",
                    "origin": [-1.0, 0.5, 0.5],
                    "raw_direction": [1.0, 0.0, 0.0],
                    "window": [0.0, 8.0],
                    "dead_intervals": [],
                }
            ]
        )
        projector.register_pose("p", {})
        masked = [[i, 0, 0] for i in range(3)]
        req = Request(
            pose="p", masked=masked, weights=[1.0], mode="sum", coverage_ratio=0.0
        )
        result = projector.project(req, np.ones(grid.nvoxel))
        ev = result.evidences[0]
        # 屏蔽整段移出标称支持：未屏蔽与证据长度同时归零，
        # 按空支持处理（不交付、不参与伴随）。
        self.assertEqual(ev.unmasked_length, 0.0)
        self.assertEqual(ev.evidenced_length, 0.0)
        self.assertEqual(ev.status, RayStatus.EMPTY_SUPPORT)

    def test_face_collinear_ray_attribution_does_not_drift(self):
        grid, projector = make_projector()
        projector.register_rays(
            [
                {
                    "id": "on",
                    "origin": [-1.0, 1.0, 0.5],
                    "raw_direction": [1.0, 0.0, 0.0],
                    "window": [0.0, 8.0],
                    "dead_intervals": [],
                }
            ]
        )
        projector.register_pose("p", {})
        topo = projector.topology_for("p", "on")
        self.assertTrue(
            all(grid.unflatten(s.voxel)[1] == 1 for s in topo.segments)
        )
        # 同一拓扑重复构建必须逐点相同（缓存与重算一致）。
        again = projector.topology_for("p", "on")
        self.assertEqual(
            [(s.voxel, s.t0, s.t1) for s in again.segments],
            [(s.voxel, s.t0, s.t1) for s in topo.segments],
        )

    def test_build_evidence_idempotent_per_request(self):
        grid, projector = make_projector()
        projector.register_rays(
            [
                {
                    "id": "r",
                    "origin": [-1.0, 0.5, 0.5],
                    "raw_direction": [1.0, 0.0, 0.0],
                    "window": [0.0, 8.0],
                    "dead_intervals": [[2.0, 2.5]],
                }
            ]
        )
        projector.register_pose("p", {})
        topo = projector.topology_for("p", "r")
        masked = masked_flat_set(grid, [[2, 0, 0]])
        ev1 = build_evidence(grid, topo, 0, masked, ((2.0, 2.5),), 1.0, "sum", 0.0)
        ev2 = build_evidence(grid, topo, 0, masked, ((2.0, 2.5),), 1.0, "sum", 0.0)
        self.assertEqual(
            [(iv.voxel, iv.t0, iv.t1) for iv in ev1.evidenced_intervals],
            [(iv.voxel, iv.t0, iv.t1) for iv in ev2.evidenced_intervals],
        )


if __name__ == "__main__":
    unittest.main()
