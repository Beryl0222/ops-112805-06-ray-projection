"""受限工作区测试：分块等价性、子域边界一致性与拓扑重用。"""

import json
import unittest
from pathlib import Path

import numpy as np

from tomoline import Grid3D, Projector, RayStatus, Request
from tomoline.workspace import (
    AccumulatorWriter,
    DenseAdapter,
    Workspace,
    WorkspaceExceeded,
)

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cases.json"


def load():
    d = json.loads(SAMPLE.read_text(encoding="utf-8"))
    grid = Grid3D(d["axes"], revision="g1")
    projector = Projector(grid)
    projector.register_rays(d["rays"])
    for name, origins in d["ray_pose_versions"].items():
        projector.register_pose(name, origins)
    volume = np.asarray(d["volume"]["values"], dtype=np.float64)
    return d, grid, projector, volume


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        self.d, self.grid, self.projector, self.volume = load()
        self.requests = [
            Request(
                pose=raw["pose"],
                masked=[tuple(m) for m in raw["masked"]],
                weights=raw["weights"],
                mode=raw["mode"],
                coverage_ratio=raw["coverage_ratio"],
            )
            for raw in self.d["requests"]
        ]

    def test_chunked_forward_matches_dense(self):
        ws = Workspace(
            self.projector,
            workspace_bytes=self.d["limits"]["workspace_bytes"],
            ray_chunk=1,
            tile_voxels=2,
        )
        for req in self.requests:
            dense = self.projector.project(req, self.volume)
            chunked = ws.project(req, DenseAdapter(self.volume))
            np.testing.assert_array_equal(chunked.values, dense.values)
            self.assertEqual(
                chunked.delivered_indices, dense.delivered_indices
            )
            for a, b in zip(chunked.evidences, dense.evidences):
                self.assertEqual(a.status, b.status)
                self.assertAlmostEqual(a.evidenced_length, b.evidenced_length)
                self.assertAlmostEqual(a.unmasked_length, b.unmasked_length)

    def test_chunked_adjoint_matches_dense(self):
        ws = Workspace(
            self.projector,
            workspace_bytes=self.d["limits"]["workspace_bytes"],
            ray_chunk=1,
            tile_voxels=1,
        )
        rng = np.random.default_rng(11)
        for req in self.requests:
            result = ws.project(req, DenseAdapter(self.volume))
            residual = rng.normal(size=len(result.delivered_indices))
            target = np.zeros(self.grid.nvoxel)
            touched = ws.adjoint(result, residual, AccumulatorWriter(target))
            expected = result.adjoint(residual)
            np.testing.assert_allclose(target, expected, atol=1e-12)
            self.assertEqual(tuple(touched), tuple(np.flatnonzero(expected).tolist()))

    def test_subdomain_boundaries_identical_to_full_path(self):
        # 子域过滤只复用整域分段，不重算交点：拼回后逐段相等。
        ws = Workspace(self.projector, workspace_bytes=4096, tile_voxels=3)
        topo = self.projector.topology_for("p1", "face")
        all_voxels = list(range(self.grid.nvoxel))
        rebuilt = []
        for start in range(0, len(all_voxels), ws.tile_voxels):
            tile = all_voxels[start : start + ws.tile_voxels]
            rebuilt.extend(ws.split_segments_on_tile(topo.segments, tile))
        self.assertEqual(
            [(s.voxel, s.t0, s.t1) for s in rebuilt],
            [(s.voxel, s.t0, s.t1) for s in topo.segments],
        )

    def test_workspace_budget_enforced(self):
        with self.assertRaises(WorkspaceExceeded):
            Workspace(
                self.projector,
                workspace_bytes=64,
                ray_chunk=4,
                tile_voxels=100,
            )

    def test_reader_only_sees_tile_sized_blocks(self):
        ws = Workspace(
            self.projector, workspace_bytes=32768, ray_chunk=1, tile_voxels=2
        )
        seen_sizes = []

        class RecordingReader:
            def read(self, voxels):
                seen_sizes.append(len(voxels))
                return np.asarray(self_volume, dtype=np.float64)[np.asarray(voxels)]

        self_volume = self.volume
        req = self.requests[0]
        ws.project(req, RecordingReader())
        self.assertTrue(seen_sizes)
        self.assertLessEqual(max(seen_sizes), 2)

    def test_topology_reused_across_weight_and_mask_changes(self):
        # 两次请求仅权重/屏蔽不同：必须命中同一缓存拓扑对象。
        req_a, req_b = self.requests[0], self.requests[1]
        self.assertEqual(req_a.pose, req_b.pose)
        topo_before = self.projector.topology_for("p1", "face")
        self.projector.project(req_a, self.volume)
        self.projector.project(req_b, self.volume)
        self.assertIs(self.projector.topology_for("p1", "face"), topo_before)

    def test_new_pose_builds_new_topology_but_old_adjoint_still_valid(self):
        old_result = self.projector.project(self.requests[0], self.volume)
        old_topo = self.projector.topology_for("p1", "face")
        new_topo = self.projector.topology_for("p2", "face")
        self.assertIsNot(old_topo, new_topo)
        # 旧投影仍持有旧证据，伴随照常履行。
        residual = np.ones(len(old_result.delivered_indices))
        gradient_old = old_result.adjoint(residual)
        new_result = self.projector.project(self.requests[2], self.volume)
        gradient_after = old_result.adjoint(residual)
        np.testing.assert_array_equal(gradient_old, gradient_after)
        # 新位姿确实让 face 改变了归属（y 从 1.0 变为 0.9）。
        self.assertTrue(
            any(
                self.grid.unflatten(iv.voxel)[1] == 0
                for iv in new_result.evidences[0].evidenced_intervals
            )
        )
        self.assertTrue(
            all(
                self.grid.unflatten(iv.voxel)[1] == 1
                for iv in old_result.evidences[0].evidenced_intervals
            )
        )

    def test_large_grid_does_not_require_resident_matrix(self):
        # 资料给定的大规模网格只实例化轻量边界对象与单射线拓扑，
        # 不分配任何 nvoxel×nray 规模的矩阵。
        shape = self.d["limits"]["large_volume"]
        axes = [np.arange(n + 1, dtype=np.float64) for n in shape]
        big = Grid3D(axes, revision="big")
        projector = Projector(big)
        projector.register_rays(
            [
                {
                    "id": "r",
                    "origin": [-1.0, 0.0, 0.0],
                    "raw_direction": [1.0, 0.0, 0.0],
                    "window": [0.0, 5.0],
                    "dead_intervals": [],
                }
            ]
        )
        projector.register_pose("p", {})
        topo = projector.topology_for("p", "r")
        # 窗口 [0,5) 内网格部分为 x∈[1,5)，恰好 4 个完整体素。
        self.assertEqual(len(topo.segments), 4)
        self.assertAlmostEqual(topo.nominal_length, 4.0)

    def test_residual_alignment_rejected(self):
        ws = Workspace(self.projector, workspace_bytes=4096)
        result = ws.project(self.requests[0], DenseAdapter(self.volume))
        target = np.zeros(self.grid.nvoxel)
        with self.assertRaises(ValueError):
            ws.adjoint(result, [1.0, 2.0, 3.0], AccumulatorWriter(target))


if __name__ == "__main__":
    unittest.main()
