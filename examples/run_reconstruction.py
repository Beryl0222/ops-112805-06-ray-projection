#!/usr/bin/env python3
"""端到端示例：从交换资料构建投影仪，执行前向、覆盖登记与严格伴随。

运行：
    python3 examples/run_reconstruction.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from tomoline import Grid3D, Projector, RayStatus, Request
from tomoline.workspace import AccumulatorWriter, DenseAdapter, Workspace


def main() -> None:
    data = json.loads((ROOT / "examples" / "cases.json").read_text(encoding="utf-8"))

    grid = Grid3D(data["axes"], revision="grid-1")
    projector = Projector(grid)
    projector.register_rays(data["rays"])
    for version, origins in data["ray_pose_versions"].items():
        projector.register_pose(version, origins)

    volume = np.asarray(data["volume"]["values"], dtype=np.float64)
    request = Request(
        pose=data["requests"][0]["pose"],
        masked=[tuple(m) for m in data["requests"][0]["masked"]],
        weights=data["requests"][0]["weights"],
        mode=data["requests"][0]["mode"],
        coverage_ratio=data["requests"][0]["coverage_ratio"],
    )

    print("== 整域前向 ==")
    result = projector.project(request, volume)
    for item in result.report():
        print(
            f"{item.ray_id:>9} | {item.status.value:>21} | "
            f"nominal={item.nominal_length:5.3f} unmasked={item.unmasked_length:5.3f} "
            f"evidenced={item.evidenced_length:5.3f} coverage={item.coverage:6.4f} "
            f"value={item.value: .6f}"
        )
    print("可计入损失的射线:", [result.rays[i].ray_id for i in result.delivered_indices])
    print("缺资格射线:", [result.rays[i].ray_id for i in result.disqualified_indices])

    print("\n== 严格伴随（残差只对交付射线给出）==")
    residuals = np.linspace(-1.0, 1.0, num=len(result.delivered_indices))
    gradient, touched = result.adjoint_touched_voxels(residuals)
    print("残差落到的物理体素 [x,y,z]:", [grid.unflatten(v) for v in touched])
    print("梯度（C 序）:", np.round(gradient, 6))

    print("\n== 受限工作区分块执行（预算 %d 字节）==" % data["limits"]["workspace_bytes"])
    workspace = Workspace(
        projector,
        workspace_bytes=data["limits"]["workspace_bytes"],
        ray_chunk=1,
        tile_voxels=2,
    )
    chunked = workspace.project(request, DenseAdapter(volume))
    tiled_gradient = np.zeros(grid.nvoxel)
    workspace.adjoint(
        chunked, residuals, AccumulatorWriter(tiled_gradient)
    )
    print("分块前向与整域逐位相等:", bool(np.array_equal(chunked.values, result.values)))
    print("分块伴随与整段遍历一致:", bool(np.allclose(tiled_gradient, gradient, atol=1e-12)))

    print("\n== 伴随恒等式 <r, A x> = <A^T r, x> ==")
    x = np.linspace(0.1, 1.3, num=grid.nvoxel)
    ax = np.array(
        [
            float(projector.matrix_row(result, ray_index) @ x)
            for ray_index in result.delivered_indices
        ]
    )
    lhs = float(residuals @ ax)
    rhs = float(gradient @ x)
    print(f"lhs={lhs:.12f}  rhs={rhs:.12f}  一致={np.isclose(lhs, rhs, atol=data['limits']['atol'])}")

    print("\n== 新位姿不影响既有投影的伴随 ==")
    new_request = Request(
        pose=data["requests"][2]["pose"],
        masked=[tuple(m) for m in data["requests"][2]["masked"]],
        weights=data["requests"][2]["weights"],
        mode=data["requests"][2]["mode"],
        coverage_ratio=data["requests"][2]["coverage_ratio"],
    )
    projector.project(new_request, volume)  # 登记新位姿路径
    again = result.adjoint(residuals)
    print("旧结果伴随保持不变:", bool(np.array_equal(again, gradient)))
    print("状态枚举仍可区分:", {s.name for s in RayStatus})


if __name__ == "__main__":
    main()
