"""请求语义测试：屏蔽、失效、零读数、覆盖门槛与严格伴随。"""

import json
import unittest
from pathlib import Path

import numpy as np

from tomoline import Grid3D, Projector, RayStatus, Request

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cases.json"
ATOL = 1e-10


class SampleProjectorMixin:
    def build(self):
        d = json.loads(SAMPLE.read_text(encoding="utf-8"))
        grid = Grid3D(d["axes"], revision="g1")
        projector = Projector(grid)
        projector.register_rays(d["rays"])
        for name, origins in d["ray_pose_versions"].items():
            projector.register_pose(name, origins)
        volume = np.asarray(d["volume"]["values"], dtype=np.float64)
        return d, grid, projector, volume


class EvidenceSemanticsTest(SampleProjectorMixin, unittest.TestCase):
    def setUp(self):
        self.d, self.grid, self.projector, self.volume = self.build()

    def test_three_facts_are_distinct(self):
        # 1) 体素屏蔽：移出标称支持（未屏蔽长度下降）。
        req_mask = Request(
            pose="p1",
            masked=[[1, 1, 0]],
            weights=[1, 1, 1, 1],
            mode="sum",
            coverage_ratio=0.0,
        )
        res_mask = self.projector.project(req_mask, self.volume)
        face = next(r for r in res_mask.report() if r.ray_id == "face")
        self.assertAlmostEqual(face.nominal_length, 5.0)
        self.assertAlmostEqual(face.unmasked_length, 3.5)  # 屏蔽段 1.5 被移除
        self.assertNotIn(self.grid.flat_id((1, 1, 0)), face.coefficients)

        # 2) 探测器失效：几何保留，仅证据被扣除。
        req_dead = Request(
            pose="p1", masked=[], weights=[1, 1, 1, 1], mode="sum", coverage_ratio=0.0
        )
        res_dead = self.projector.project(req_dead, self.volume)
        face_dead = next(r for r in res_dead.report() if r.ray_id == "face")
        self.assertAlmostEqual(face_dead.unmasked_length, 5.0)
        self.assertAlmostEqual(face_dead.evidenced_length, 3.7)

        # 3) 权重为零：射线仍交付，覆盖与长度照常，读口为零。
        req_zero = Request(
            pose="p1",
            masked=[],
            weights=[0.0, 1, 1, 1],
            mode="sum",
            coverage_ratio=0.0,
        )
        res_zero = self.projector.project(req_zero, self.volume)
        face_zero = next(r for r in res_zero.report() if r.ray_id == "face")
        self.assertEqual(face_zero.status, RayStatus.DELIVERED)
        self.assertEqual(face_zero.value, 0.0)
        self.assertAlmostEqual(face_zero.evidenced_length, 3.7)

    def test_dead_interval_half_open_endpoint(self):
        # 失效区间端点恰好落在体素界面上：半开扣除，归属仍稳定。
        req = Request(
            pose="p1", masked=[], weights=[1, 1, 1, 1], mode="sum", coverage_ratio=0.0
        )
        result = self.projector.project(req, self.volume)
        face = result.evidences[0]
        # face 失效 [2.3, 3.6]：证据 5 - 1.3 = 3.7。
        self.assertAlmostEqual(face.evidenced_length, 3.7)
        covered_t = [
            (round(iv.t0, 12), round(iv.t1, 12))
            for iv in face.evidenced_intervals
            if iv.voxel == self.grid.flat_id((1, 1, 0))
        ]
        # 体素 1 占 [2, 3.5)，失效 [2.3, 3.6) 后仅剩半开的 [2, 2.3)。
        self.assertEqual(covered_t, [(2.0, 2.3)])
        # 失效终点 3.6 落在体素 2 内：体素 2 的证据从 3.6 起算（半开）。
        v2_parts = [
            (round(iv.t0, 12), round(iv.t1, 12))
            for iv in face.evidenced_intervals
            if iv.voxel == self.grid.flat_id((2, 1, 0))
        ]
        self.assertEqual(v2_parts, [(3.6, 6.0)])

    def test_coverage_gate_blocks_delivery_and_adjoint(self):
        req = Request(
            pose="p1",
            masked=[],
            weights=[1, 1, 1, 1],
            mode="sum",
            coverage_ratio=0.65,
        )
        result = self.projector.project(req, self.volume)
        statuses = {r.ray_id: r.status for r in result.report()}
        self.assertEqual(statuses["reverse"], RayStatus.INSUFFICIENT_COVERAGE)
        self.assertEqual(statuses["outside"], RayStatus.EMPTY_SUPPORT)
        self.assertEqual(statuses["face"], RayStatus.DELIVERED)
        self.assertEqual(
            result.disqualified_indices,
            tuple(i for i, e in enumerate(result.evidences) if not e.delivered),
        )
        # 覆盖不足时不提供归一化值：mean 系数必须为零。
        reverse_ev = result.evidences[3]
        self.assertEqual(reverse_ev.coefficient, 0.0)
        # 残差只接受交付射线。
        with self.assertRaises(ValueError):
            result.adjoint({rid: 1.0 for rid in self.projector.ray_ids})
        with self.assertRaises(ValueError):
            result.adjoint([1.0, 1.0, 1.0])  # 长度也不匹配（只有 2 条交付）

    def test_empty_support_never_delivered_even_at_zero_threshold(self):
        req = Request(
            pose="p1", masked=[], weights=[1, 1, 1, 1], mode="sum", coverage_ratio=0.0
        )
        result = self.projector.project(req, self.volume)
        outside = next(r for r in result.report() if r.ray_id == "outside")
        self.assertEqual(outside.status, RayStatus.EMPTY_SUPPORT)

    def test_mean_mode_uses_evidenced_length_only(self):
        req = Request(
            pose="p1", masked=[], weights=[2, 1, 1, 1], mode="mean", coverage_ratio=0.1
        )
        result = self.projector.project(req, self.volume)
        face = next(r for r in result.report() if r.ray_id == "face")
        # 积分（证据段）= face sum 模式去权重值 15.6；mean = 15.6 / 3.7，再乘权重 2。
        self.assertAlmostEqual(face.value, 2.0 * 15.6 / 3.7, places=12)

    def test_request_validation(self):
        with self.assertRaises(ValueError):
            Request(pose="p1", mode="median")
        with self.assertRaises(ValueError):
            Request(pose="p1", coverage_ratio=1.5)


class AdjointTest(SampleProjectorMixin, unittest.TestCase):
    def setUp(self):
        self.d, self.grid, self.projector, self.volume = self.build()

    def test_dot_product_identity_all_requests(self):
        rng = np.random.default_rng(7)
        for raw in self.d["requests"]:
            req = Request(
                pose=raw["pose"],
                masked=[tuple(m) for m in raw["masked"]],
                weights=raw["weights"],
                mode=raw["mode"],
                coverage_ratio=raw["coverage_ratio"],
            )
            result = self.projector.project(req, self.volume)
            n_delivered = len(result.delivered_indices)
            residual = rng.normal(size=n_delivered)
            gradient = result.adjoint(residual)

            # 独立重建有效矩阵行，验证 <r, A x> == <A^T r, x>。
            x = rng.normal(size=self.grid.nvoxel)
            ax = np.zeros(n_delivered)
            for local, ray_index in enumerate(result.delivered_indices):
                row = self.projector.matrix_row(result, ray_index)
                ax[local] = float(row @ x)
            lhs = float(residual @ ax)
            rhs = float(gradient @ x)
            self.assertAlmostEqual(lhs, rhs, delta=ATOL)

    def test_adjoint_uses_frozen_request_only(self):
        # 用请求 A 构建结果，随后换掩码/权重做请求 B；A 的伴随必须仍按 A 解释。
        req_a = Request(
            pose="p1",
            masked=[[1, 1, 0]],
            weights=[1, 2, 1, 0.5],
            mode="mean",
            coverage_ratio=0.65,
        )
        result_a = self.projector.project(req_a, self.volume)
        req_b = Request(
            pose="p1", masked=[], weights=[2, 1, 1, 1], mode="sum", coverage_ratio=0.15
        )
        _ = self.projector.project(req_b, self.volume)  # 不得影响 result_a

        residual = [0.25, -1.5]  # face, diagonal
        gradient, touched = result_a.adjoint_touched_voxels(residual)
        # 被屏蔽体素 (1,1,0) 绝不接收残差。
        self.assertNotIn(self.grid.flat_id((1, 1, 0)), touched)
        # 手工核对 face 的一个伴随元：w/evidenced * 段长。
        face_ev = result_a.evidences[0]
        v010 = self.grid.flat_id((0, 1, 0))
        expected = 0.25 * (1.0 / face_ev.evidenced_length) * 1.0
        self.assertAlmostEqual(gradient[v010], expected, places=12)
        # 权重为 0 的交付射线（若有）不产生写入；本请求 reverse 缺资格。
        self.assertEqual(
            set(touched),
            set().union(
                *(rr.coefficients.keys() for rr in result_a.report() if rr.status is RayStatus.DELIVERED)
            ),
        )

    def test_zero_weight_ray_delivers_but_writes_nothing(self):
        req = Request(
            pose="p1",
            masked=[],
            weights=[0.0, 1.0, 1.0, 1.0],
            mode="sum",
            coverage_ratio=0.0,
        )
        result = self.projector.project(req, self.volume)
        self.assertIn(0, result.delivered_indices)
        gradient = result.adjoint(np.ones(len(result.delivered_indices)))
        face_voxels = {iv.voxel for iv in result.evidences[0].evidenced_intervals}
        self.assertTrue(all(gradient[v] == 0.0 for v in face_voxels))

    def test_diagonal_exact_adjoint_entries(self):
        req = Request(
            pose="p1", masked=[], weights=[1, 1, 1, 1], mode="sum", coverage_ratio=0.0
        )
        result = self.projector.project(req, self.volume)
        diag = result.evidences[1]
        h = np.sqrt(3.0)
        # 非等距网格：z 在 t=1.5√3 先跨界，故 (0,0,0) 段长 0.5√3，
        # (0,0,1) 段长 0.5√3，(1,1,1) 段长 √3；合计 2√3。
        self.assertAlmostEqual(diag.evidenced_length, 2 * h, places=12)
        # 交付顺序即登记顺序；只给 diagonal（下标 1）赋残差 3。
        residual = np.zeros(len(result.delivered_indices))
        residual[result.delivered_indices.index(1)] = 3.0
        gradient = result.adjoint(residual)
        # 残差 3 × 段长系数（sum 模式无归一化、权重 1）。
        self.assertAlmostEqual(
            gradient[self.grid.flat_id((0, 0, 0))], 3.0 * 0.5 * h, places=12
        )
        self.assertAlmostEqual(
            gradient[self.grid.flat_id((1, 1, 1))], 3.0 * h, places=12
        )


if __name__ == "__main__":
    unittest.main()
