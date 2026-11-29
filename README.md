# 非等距扫描的射线位姿、体素和掩码

CPU/NumPy 实现的三维非等距网格分段线投影与**严格伴随**库。输入字段含义见
[交换约定](exchange.md)，参考输入位于 `examples/cases.json`。

## 安装与测试

使用 Python 3.11.2：

```sh
python3 -m pip install -r requirements.txt
python3 -m json.tool examples/cases.json
python3 -m unittest discover -s tests -v
```

端到端示例（前向、覆盖登记、受限工作区分块、伴随恒等式）：

```sh
python3 examples/run_reconstruction.py
```

## 包结构

| 模块 | 职责 |
| --- | --- |
| `tomoline/geometry.py` | 升序轴边界、半开体素 `[下界,上界)`、射线网格精确分段遍历 |
| `tomoline/evidence.py` | 体素屏蔽、探测器失效、读数权重、覆盖门槛与前向系数 |
| `tomoline/projector.py` | 位姿版本、拓扑缓存、前向结果冻结与严格伴随 |
| `tomoline/workspace.py` | 字节预算受限的射线分块/体素子域分块前向与伴随 |

## 语义要点

* **半开归属稳定**：体素为 `[下界,上界)`；射线与内面共线归高侧，
  出口截断，单触点不贡献长度；多轴同参数穿越格角时不产生零长度分段。
* **三类事实互不混淆**：
  * 体素屏蔽把整段移出标称支持（未屏蔽长度与证据长度同时下降）；
  * 探测器半开失效区间只扣除该段证据，几何路径仍计入未屏蔽长度；
  * 权重为零表示确认读数为零，射线照常交付，只是读口与伴随贡献为零。
* **两种长度同时交付**：每条射线登记 `nominal_length`（网格内窗口内）、
  `unmasked_length`（未屏蔽路径长度）与 `evidenced_length`
  （实际有证据的路径长度），覆盖为 `evidenced / nominal`。
* **覆盖门槛**：覆盖不足或标称/未屏蔽支持为空时射线缺资格，
  不提供归一化值，也不参与伴随；`sum`/`mean` 模式按约定归一化，
  权重乘在读口值上。
* **严格伴随**：`ProjectionResult` 冻结该请求真实交付的有效区间、
  权重与归一化，伴随只能按它解释残差；之后修改权重/屏蔽或登记新位姿
  都不会重解释旧残差。残差只接受交付射线，未交付射线的 id 会被拒绝。
* **拓扑重用**：分段拓扑只依赖网格版本与射线位姿，按
  `(位姿版本, 射线)` 缓存；权重、遮挡、门槛变化直接复用，
  新位姿生成独立新拓扑，旧结果持有的旧拓扑仍可履行伴随。
* **受限工作区**：全阵列投影矩阵从不驻留内存。`Workspace` 按字节预算
  做射线批 × 体素子域分块；子域只过滤整域分段、不重算交点，
  因此同一路径在整域与子域上的边界逐点一致，分块结果与整域逐位相等。

## 最小用法

```python
import numpy as np
from tomoline import Grid3D, Projector, Request
from tomoline.workspace import Workspace, DenseAdapter, AccumulatorWriter

grid = Grid3D(axes, revision="grid-1")
projector = Projector(grid)
projector.register_rays(rays)                 # id/origin/raw_direction/window/dead
projector.register_pose("p1", pose_origins)   # 可重用同网格的不同原点

request = Request(
    pose="p1",
    masked=[[1, 1, 0]],
    weights=[1.0, 2.0, 1.0, 0.5],
    mode="mean",
    coverage_ratio=0.65,
)
result = projector.project(request, volume_values)

for item in result.report():
    print(item.ray_id, item.status, item.unmasked_length,
          item.evidenced_length, item.coverage, item.value)

gradient, touched_voxels = result.adjoint_touched_voxels(residuals)

# 工作区受限时的等价分块执行：
workspace = Workspace(projector, workspace_bytes=32768, ray_chunk=1, tile_voxels=2)
chunked = workspace.project(request, DenseAdapter(volume_values))
target = np.zeros(grid.nvoxel)
touched = workspace.adjoint(chunked, residuals, AccumulatorWriter(target))
```

随附测试读取合成资料并检查约定涉及的代表性输入；`tests/reference_sampler.py`
提供不依赖生产遍历的独立密集采样参考实现，用于随机模糊交叉验证前向矩阵与
伴随恒等式。
