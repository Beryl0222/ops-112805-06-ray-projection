"""三维非等距网格的分段线投影与严格伴随（CPU/NumPy 实现）。

模块职责：

* :class:`~tomoline.geometry.Grid3D`：升序轴边界、半开体素
  ``[下界, 上界)``、C 序扁平体素编号。
* :class:`~tomoline.geometry.RayTopology`：单条射线在网格内的分段表，
  只依赖网格版本与射线位姿，可在多次请求间重用。
* :class:`~tomoline.projector.Projector`：登记位姿版本、构建/缓存拓扑，
  按请求（权重、体素屏蔽、读数模式、覆盖门槛）执行前向投影，
  并由前向真实交付的区间、权重与归一化严格构造伴随。
* :class:`~tomoline.workspace.Workspace`：调用方受限工作区，
  全阵列投影矩阵从不驻留内存，前向/伴随按射线分块、按体素子域分块，
  且子域边界与整条射线遍历使用完全相同的切分点。

交换约定见仓库根目录 ``exchange.md``。
"""

from .geometry import Grid3D, RayTopology, Segment
from .projector import (
    ProjectionResult,
    Projector,
    RayStatus,
    Request,
    RequestResult,
)
from .workspace import Workspace, WorkspaceExceeded

__all__ = [
    "Grid3D",
    "RayTopology",
    "Segment",
    "Projector",
    "Request",
    "ProjectionResult",
    "RequestResult",
    "RayStatus",
    "Workspace",
    "WorkspaceExceeded",
]
