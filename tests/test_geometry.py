"""几何遍历测试：半开体素、界面归属、格角与窗口截断。"""

import unittest

import numpy as np

from tomoline import Grid3D
from tomoline.geometry import RayTopology


def lengths(topo: RayTopology):
    return [round(seg.length, 12) for seg in topo.segments]


class GeometryTest(unittest.TestCase):
    def setUp(self):
        # 与交换资料一致的非等距网格。
        self.grid = Grid3D(
            [[0.0, 1.0, 2.5, 5.0], [0.0, 1.0, 3.0], [0.0, 0.5, 2.0]],
            revision="g1",
        )

    def test_axis_validation(self):
        with self.assertRaises(ValueError):
            Grid3D([[0.0, 1.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            Grid3D([[0.0], [0.0, 1.0], [0.0, 1.0]])

    def test_nonuniform_face_ray(self):
        # 资料中的 face 射线：y=1 恰在内面上，归高侧 j=1。
        topo = self.grid.traverse(
            origin=(-1.0, 1.0, 0.3),
            unit_direction=(1.0, 0.0, 0.0),
            window=(0.0, 8.0),
        )
        self.assertEqual(lengths(topo), [1.0, 1.5, 2.5])
        self.assertEqual(
            [self.grid.unflatten(s.voxel) for s in topo.segments],
            [(0, 1, 0), (1, 1, 0), (2, 1, 0)],
        )
        self.assertAlmostEqual(topo.nominal_length, 5.0)
        self.assertAlmostEqual(topo.t_enter, 1.0)
        self.assertAlmostEqual(topo.t_exit, 6.0)

    def test_inner_face_goes_to_high_side(self):
        # 同一条线 y=1.0，与略低于界面的 y=0.999999 必须分属不同体素带。
        on_face = self.grid.traverse((-1.0, 1.0, 0.3), (1, 0, 0), (0, 8))
        below = self.grid.traverse((-1.0, 1.0 - 1e-9, 0.3), (1, 0, 0), (0, 8))
        self.assertTrue(all(self.grid.unflatten(s.voxel)[1] == 1 for s in on_face.segments))
        self.assertTrue(all(self.grid.unflatten(s.voxel)[1] == 0 for s in below.segments))

    def test_outer_lower_boundary_included_upper_excluded(self):
        # 起点恰在 x 下外边界上：归属体素 0，长度完整。
        lower = self.grid.traverse((0.0, 0.5, 0.3), (1, 0, 0), (0.0, 8.0))
        self.assertEqual(self.grid.unflatten(lower.segments[0].voxel)[0], 0)
        self.assertAlmostEqual(lower.nominal_length, 5.0)
        # 终点恰在上外边界：出口截断，最后一个触点不额外产生长度。
        upper = self.grid.traverse((0.0, 0.5, 0.3), (1, 0, 0), (0.0, 5.0))
        self.assertAlmostEqual(upper.nominal_length, 5.0)
        self.assertLess(upper.segments[-1].t1, 5.0 + 1e-12)

    def test_tangent_touch_has_no_length(self):
        # 沿 z=2 上界面的射线只触不进：空拓扑。
        topo = self.grid.traverse((-1.0, 0.5, 2.0), (1.0, 0.0, 0.0), (0.0, 8.0))
        self.assertEqual(topo.segments, ())
        self.assertEqual(topo.nominal_length, 0.0)

    def test_outside_ray_empty(self):
        topo = self.grid.traverse((-1.0, 3.0, 0.3), (1.0, 0.0, 0.0), (0.0, 8.0))
        self.assertEqual(topo.nominal_length, 0.0)

    def test_window_clips_grid_path(self):
        full = self.grid.traverse((-1.0, 1.0, 0.3), (1, 0, 0), (0.0, 8.0))
        clipped = self.grid.traverse((-1.0, 1.0, 0.3), (1, 0, 0), (2.0, 4.0))
        self.assertAlmostEqual(clipped.nominal_length, 2.0)
        self.assertAlmostEqual(clipped.t_enter, 2.0)
        self.assertAlmostEqual(clipped.t_exit, 4.0)
        self.assertLess(clipped.nominal_length, full.nominal_length)

    def test_corner_crossing_is_stable(self):
        # 单位网格上的体对角线：格角 (1,1,1) 处三轴同时穿越，
        # 中间瞬间不产生正长度分段。
        g = Grid3D([[0.0, 1.0, 2.0]] * 3)
        topo = g.traverse((-1.0, -1.0, -1.0), (1 / np.sqrt(3),) * 3, (0.0, 10.0))
        self.assertEqual(len(topo.segments), 2)
        self.assertEqual(
            [g.unflatten(s.voxel) for s in topo.segments],
            [(0, 0, 0), (1, 1, 1)],
        )
        self.assertAlmostEqual(topo.segments[0].t1, topo.segments[1].t0)
        self.assertAlmostEqual(topo.nominal_length, 2.0 * np.sqrt(3))

    def test_reverse_direction(self):
        # 反向射线：步长为 -1，体素顺序从高到低，窗口从新原点起算。
        topo = self.grid.traverse((5.0, 0.5, 0.1), (-1.0, 0.0, 0.0), (0.0, 5.0))
        self.assertEqual(
            [self.grid.unflatten(s.voxel) for s in topo.segments],
            [(2, 0, 0), (1, 0, 0), (0, 0, 0)],
        )
        self.assertAlmostEqual(topo.nominal_length, 5.0)

    def test_direction_must_be_unit_and_nonzero(self):
        with self.assertRaises(ValueError):
            self.grid.traverse((0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0))
        with self.assertRaises(ValueError):
            self.grid.traverse((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.0))

    def test_entry_on_lower_face_with_signed_zero_noise(self):
        # 回归：入口点经浮点计算落在下外界面上（可能得到 -0.0），
        # 半开约定必须稳定归入体素 0，而不是产生 -1 越界下标。
        g = Grid3D(
            [
                [0.0, 1.2104, 2.4044, 3.7208],
                [0.0, 1.0308, 1.5075, 2.2936, 3.077],
                [0.0, 0.9956, 1.7148, 2.7581],
            ]
        )
        topo = g.traverse(
            origin=[1.2209, -0.9151, 0.5067],
            unit_direction=tuple(np.asarray([0.0447, 0.9128, 0.4059]) / np.linalg.norm([0.0447, 0.9128, 0.4059])),
            window=(0.0, 5.211543576174268),
        )
        self.assertTrue(topo.segments)
        self.assertTrue(all(0 <= s.voxel < g.nvoxel for s in topo.segments))
        self.assertEqual(g.unflatten(topo.segments[0].voxel)[1], 0)

    def test_corner_crossing_mixed_axis_signs(self):
        # 回归：格角处多轴同参数穿越且方向分量符号不同（如 +x、+y、-z），
        # 每个轴必须按自己的符号步进，不能共用首个事件轴的符号。
        g = Grid3D([[0.0, 1.0, 2.0]] * 3)
        direction = np.array([1.0, 1.0, -1.0]) / np.sqrt(3.0)
        topo = g.traverse((-1.0, -1.0, 3.0), tuple(direction), (0.0, 10.0))
        self.assertTrue(all(0 <= s.voxel < g.nvoxel for s in topo.segments))
        ijk_path = [g.unflatten(s.voxel) for s in topo.segments]
        # 入口时 x、y 在体素 0，z 已穿过 z=2 界面落在体素 1；
        # 穿越角点后 x、y 升到 1，z 降到 0。
        self.assertEqual(ijk_path[0], (0, 0, 1))
        self.assertEqual(ijk_path[-1], (1, 1, 0))
        z_indices = [ijk[2] for ijk in ijk_path]
        self.assertEqual(z_indices, sorted(z_indices, reverse=True))
        x_indices = [ijk[0] for ijk in ijk_path]
        self.assertEqual(x_indices, sorted(x_indices))

    def test_flat_id_roundtrip(self):
        for ijk in [(0, 0, 0), (2, 1, 1), (0, 1, 0)]:
            self.assertEqual(self.grid.unflatten(self.grid.flat_id(ijk)), ijk)
        with self.assertRaises(ValueError):
            self.grid.flat_id((3, 0, 0))


if __name__ == "__main__":
    unittest.main()
