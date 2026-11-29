"""独立参考实现：密集采样构造参考前向矩阵，仅用于交叉验证。

该模块刻意不依赖 :mod:`tomoline.geometry` 的分段遍历，
而是沿每条射线以很小的固定步长采样、按半开体素定位归属，
独立估计各体素的有证据长度，用于检验生产实现的分段与伴随系数。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from tomoline import Grid3D
from tomoline.evidence import RayStatus
from tomoline.projector import Projector, Request


def reference_row(
    grid: Grid3D,
    origin: Sequence[float],
    unit_direction: Sequence[float],
    window: tuple[float, float],
    dead_intervals: Sequence[Sequence[float]],
    masked_flat: frozenset[int],
    step: float,
) -> np.ndarray:
    """中点采样法估计单条射线的体素长度向量（屏蔽与失效均生效）。"""
    o = np.asarray(origin, dtype=np.float64)
    d = np.asarray(unit_direction, dtype=np.float64)
    lengths = np.zeros(grid.nvoxel, dtype=np.float64)
    t = window[0] + step / 2.0
    bounds = grid.bounds
    while t < window[1]:
        point = o + d * t
        inside = all(b[0] <= point[a] < b[-1] for a, b in enumerate(bounds))
        if inside:
            ijk = [
                int(np.searchsorted(bounds[a], point[a], side="right")) - 1
                for a in range(3)
            ]
            voxel = grid.flat_id(ijk)
            dead = any(c0 <= t < c1 for c0, c1 in dead_intervals)
            if voxel not in masked_flat and not dead:
                lengths[voxel] += step
        t += step
    return lengths


def fuzz_adjoint(seed: int = 0, n_cases: int = 40) -> None:
    """随机网格/射线/请求下，生产实现与参考矩阵的伴随恒等式校验。"""
    rng = np.random.default_rng(seed)
    for case in range(n_cases):
        axes = [
            np.cumsum(np.concatenate(([0.0], rng.uniform(0.3, 1.4, size=n))))
            for n in (rng.integers(2, 5), rng.integers(2, 5), rng.integers(2, 5))
        ]
        grid = Grid3D(axes, revision=f"fuzz-{case}")
        projector = Projector(grid)
        rays = []
        n_rays = int(rng.integers(2, 5))
        for r in range(n_rays):
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            origin = rng.uniform(-2.0, 2.0, size=3)
            window = (0.0, float(rng.uniform(2.0, 6.0)))
            rays.append(
                {
                    "id": f"r{r}",
                    "origin": origin.tolist(),
                    "raw_direction": direction.tolist(),
                    "window": list(window),
                    "dead_intervals": (
                        [
                            [
                                float(rng.uniform(0.0, window[1] * 0.5)),
                                float(rng.uniform(window[1] * 0.5, window[1])),
                            ]
                        ]
                        if rng.random() < 0.5
                        else []
                    ),
                }
            )
        projector.register_rays(rays)
        projector.register_pose("p", {})
        nv = grid.nvoxel
        masked = (
            [list(grid.unflatten(int(rng.integers(0, nv))))]
            if rng.random() < 0.5
            else []
        )
        mode = "sum" if rng.random() < 0.5 else "mean"
        request = Request(
            pose="p",
            masked=masked,
            weights=rng.uniform(0.5, 2.0, size=n_rays).tolist(),
            mode=mode,
            coverage_ratio=float(rng.uniform(0.0, 0.4)),
        )
        volume = rng.normal(size=nv)
        result = projector.project(request, volume)
        masked_set = frozenset(grid.flat_id(m) for m in masked)

        # 独立构造参考有效矩阵（仅交付射线）。
        rows = []
        for i, spec in enumerate(result.rays):
            ev = result.evidences[i]
            if ev.status is not RayStatus.DELIVERED:
                continue
            ref_lengths = reference_row(
                grid,
                projector.origin_for("p", spec.ray_id),
                spec.unit_direction,
                spec.window,
                spec.dead_intervals,
                masked_set,
                step=2e-4,
            )
            scale = ev.weight * ev.coefficient
            rows.append(scale * ref_lengths)
        matrix = np.asarray(rows)
        if matrix.shape[0] == 0:
            self_check = result.adjoint(np.zeros(0))
            assert self_check.shape == (nv,)
            continue

        x = rng.normal(size=nv)
        residual = rng.normal(size=matrix.shape[0])
        expected_gradient = matrix.T @ residual
        gradient = result.adjoint(residual)
        # 采样误差按总路径长度 × 步长量级控制。
        np.testing.assert_allclose(
            gradient, expected_gradient, atol=2e-3, err_msg=f"case {case}"
        )
        # 前向读数也与参考矩阵一致（参考矩阵作用于同一个随机体素向量 x）。
        ref_values = matrix @ x
        # 生产前向在 x 上重算，避免与建模用的 volume 混淆。
        result_on_x = projector.project(request, x)
        delivered_values = result_on_x.values[list(result.delivered_indices)]
        np.testing.assert_allclose(
            delivered_values, ref_values, atol=2e-3, err_msg=f"case {case}"
        )


if __name__ == "__main__":
    fuzz_adjoint()
    print("fuzz adjoint: OK")
