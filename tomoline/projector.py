"""投影仪：位姿版本、拓扑重用、前向结果与严格伴随。

设计要点：

* :class:`Projector` 持有网格与射线静态资料（原点、窗口、失效区间），
  位姿版本只允许覆盖射线原点（同一网格、同一窗口/方向的拓扑复用规则
  按资料中 ``ray_pose_versions`` 的含义实现）。
* 拓扑（:class:`~tomoline.geometry.RayTopology`）按
  ``(网格版本, 位姿版本, 射线)`` 缓存；权重、屏蔽、门槛变化不重建拓扑，
  新位姿生成新的独立拓扑，旧投影结果仍保留旧拓扑，伴随照常履行。
* :class:`ProjectionResult` 冻结该请求真实交付的有效区间、权重与
  归一化；伴随只能基于这些内容，无法被另一个掩码或默认路径重新解释。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from .evidence import (
    RayEvidence,
    RayStatus,
    Request,
    build_evidence,
    forward_coefficient,
    masked_flat_set,
)
from .geometry import Grid3D, RayTopology


@dataclass(frozen=True)
class RaySpec:
    """射线静态资料（交换资料 ``rays`` 中的一项）。"""

    ray_id: str
    origin: tuple[float, float, float]
    raw_direction: tuple[float, float, float]
    window: tuple[float, float]
    dead_intervals: tuple[tuple[float, float], ...]

    @property
    def unit_direction(self) -> tuple[float, float, float]:
        d = np.asarray(self.raw_direction, dtype=np.float64)
        return tuple(float(v) for v in (d / np.linalg.norm(d)))


@dataclass(frozen=True)
class RequestResult:
    """一条射线在一次请求中的可登记结论与计量。"""

    ray_id: str
    ray_index: int
    status: RayStatus
    weight: float
    nominal_length: float
    unmasked_length: float
    evidenced_length: float
    coverage: float
    value: float
    #: 伴随使用的体素系数（仅交付射线非空），键为扁平体素编号。
    coefficients: Mapping[int, float]
    evidence: RayEvidence


class ProjectionResult:
    """一次前向请求的冻结结果，也是伴随的唯一合法依据。

    结果对象与构建它的 :class:`Request`、每条射线的 :class:`RayEvidence`
    绑定；调用方之后修改权重、屏蔽或登记新位姿都不会影响它。
    """

    def __init__(
        self,
        grid: Grid3D,
        request: Request,
        rays: Sequence[RaySpec],
        evidences: Sequence[RayEvidence],
        values: np.ndarray,
        grid_revision: object,
    ):
        self._grid = grid
        self._request = request
        self._rays = tuple(rays)
        self._evidences = tuple(evidences)
        self._values = np.asarray(values, dtype=np.float64).copy()
        self.grid_revision = grid_revision
        self.pose = request.pose
        self._delivered_indices = tuple(
            i for i, ev in enumerate(evidences) if ev.delivered
        )

    @property
    def request(self) -> Request:
        return self._request

    @property
    def rays(self) -> tuple[RaySpec, ...]:
        return self._rays

    @property
    def evidences(self) -> tuple[RayEvidence, ...]:
        return self._evidences

    @property
    def values(self) -> np.ndarray:
        """全部射线的读口值；未交付位置为 0（调用方需按状态另行区分）。"""
        return self._values.copy()

    @property
    def delivered_indices(self) -> tuple[int, ...]:
        """可以计入损失的射线下标（按登记顺序）。"""
        return self._delivered_indices

    @property
    def disqualified_indices(self) -> tuple[int, ...]:
        """缺资格射线下标：标称空或覆盖不足。"""
        return tuple(i for i, ev in enumerate(self._evidences) if not ev.delivered)

    def status_of(self, ray_index: int) -> RayStatus:
        return self._evidences[ray_index].status

    def report(self) -> list[RequestResult]:
        """逐条射线登记资格、路径长度、覆盖、读口值与伴随系数。"""
        out: list[RequestResult] = []
        for i, (spec, ev) in enumerate(zip(self._rays, self._evidences)):
            coeffs: dict[int, float] = {}
            if ev.delivered:
                for interval in ev.evidenced_intervals:
                    coeffs[interval.voxel] = coeffs.get(interval.voxel, 0.0) + (
                        ev.weight * ev.coefficient * interval.length
                    )
            out.append(
                RequestResult(
                    ray_id=spec.ray_id,
                    ray_index=i,
                    status=ev.status,
                    weight=ev.weight,
                    nominal_length=ev.nominal_length,
                    unmasked_length=ev.unmasked_length,
                    evidenced_length=ev.evidenced_length,
                    coverage=ev.coverage,
                    value=float(self._values[i]),
                    coefficients=coeffs,
                    evidence=ev,
                )
            )
        return out

    def adjoint(self, residuals: Sequence[float] | Mapping[str, float]) -> np.ndarray:
        """严格伴随：把交付射线的残差写回对应物理体素。

        Args:
            residuals: 与 ``delivered_indices`` 对齐的一维序列；
                或射线 id 到残差的映射（只接受交付射线的 id）。

        Returns:
            长度为 ``grid.nvoxel`` 的梯度，C 序体素编号。
            未交付射线、权重为 0 的射线不产生写入；被屏蔽体素不会被
            本请求的残差触及。
        """
        ordered = self._residual_vector(residuals)
        gradient = np.zeros(self._grid.nvoxel, dtype=np.float64)
        for local, ray_index in enumerate(self._delivered_indices):
            ev = self._evidences[ray_index]
            residual = float(ordered[local])
            if residual == 0.0 or ev.weight == 0.0:
                continue
            for interval in ev.evidenced_intervals:
                gradient[interval.voxel] += (
                    residual * ev.weight * ev.coefficient * interval.length
                )
        return gradient

    def adjoint_touched_voxels(
        self, residuals: Sequence[float] | Mapping[str, float]
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        """伴随并额外返回本批残差实际落到的物理体素编号。"""
        gradient = self.adjoint(residuals)
        touched = tuple(int(v) for v in np.flatnonzero(gradient))
        return gradient, touched

    def _residual_vector(
        self, residuals: Sequence[float] | Mapping[str, float]
    ) -> np.ndarray:
        if isinstance(residuals, Mapping):
            ids = {spec.ray_id: i for i, spec in enumerate(self._rays)}
            ordered = np.zeros(len(self._delivered_indices), dtype=np.float64)
            for ray_id, value in residuals.items():
                if ray_id not in ids:
                    raise KeyError(f"未知射线 id: {ray_id}")
                ray_index = ids[ray_id]
                if ray_index not in self._delivered_indices:
                    raise ValueError(
                        f"射线 {ray_id} 在该请求中未交付，不能解释残差"
                    )
                local = self._delivered_indices.index(ray_index)
                ordered[local] = value
            return ordered
        vector = np.asarray(residuals, dtype=np.float64)
        if vector.ndim != 1 or vector.shape[0] != len(self._delivered_indices):
            raise ValueError(
                f"残差长度 {vector.shape} 与交付射线数 "
                f"{len(self._delivered_indices)} 不一致"
            )
        return vector


class Projector:
    """在固定网格上登记射线与位姿版本，执行前向/伴随。"""

    def __init__(self, grid: Grid3D):
        self.grid = grid
        self._rays: dict[str, RaySpec] = {}
        self._order: list[str] = []
        self._poses: dict[str, dict[str, tuple[float, float, float]]] = {}
        # (pose, ray_id) -> 拓扑；同一网格 revision 下长期缓存。
        self._topology: dict[tuple[str, str], RayTopology] = {}

    @property
    def ray_ids(self) -> tuple[str, ...]:
        return tuple(self._order)

    def register_rays(
        self,
        rays: Sequence[Mapping],
    ) -> None:
        """登记交换资料中的射线（id、原点、raw_direction、窗口、失效区间）。"""
        for item in rays:
            ray_id = str(item["id"])
            if ray_id in self._rays:
                raise ValueError(f"射线 id 重复: {ray_id}")
            spec = RaySpec(
                ray_id=ray_id,
                origin=tuple(float(v) for v in item["origin"]),
                raw_direction=tuple(float(v) for v in item["raw_direction"]),
                window=(float(item["window"][0]), float(item["window"][1])),
                dead_intervals=tuple(
                    (float(iv[0]), float(iv[1])) for iv in item["dead_intervals"]
                ),
            )
            # 提前在登记处归一化校验。
            np.linalg.norm(np.asarray(spec.raw_direction))
            self._rays[ray_id] = spec
            self._order.append(ray_id)

    def register_pose(
        self, version: str, origins: Mapping[str, Sequence[float]]
    ) -> None:
        """登记位姿版本：给出部分射线的新原点。

        未列出的射线沿用其登记原点。新位姿自动失去对旧拓扑的资格，
        但旧 :class:`ProjectionResult` 持有自己的拓扑，伴随不受影响。
        """
        if version in self._poses:
            raise ValueError(f"位姿版本已存在: {version}")
        overrides: dict[str, tuple[float, float, float]] = {}
        for ray_id, origin in origins.items():
            if ray_id not in self._rays:
                raise KeyError(f"位姿引用了未登记射线: {ray_id}")
            overrides[ray_id] = tuple(float(v) for v in origin)
        self._poses[version] = overrides

    def origin_for(self, pose: str, ray_id: str) -> tuple[float, float, float]:
        if pose not in self._poses:
            raise KeyError(f"未登记的位姿版本: {pose}")
        spec = self._rays[ray_id]
        return self._poses[pose].get(ray_id, spec.origin)

    def topology_for(self, pose: str, ray_id: str) -> RayTopology:
        """取得（必要时构建并缓存）某位姿下某射线的网格分段拓扑。"""
        if ray_id not in self._rays:
            raise KeyError(f"未登记射线: {ray_id}")
        key = (pose, ray_id)
        cached = self._topology.get(key)
        if cached is not None:
            return cached
        spec = self._rays[ray_id]
        origin = self.origin_for(pose, ray_id)
        topo = self.grid.traverse(origin, spec.unit_direction, spec.window)
        self._topology[key] = topo
        return topo

    def project(
        self,
        request: Request,
        volume_values: Sequence[float] | np.ndarray,
    ) -> ProjectionResult:
        """执行一次前向请求。

        Args:
            request: 位姿、屏蔽、权重、模式与覆盖门槛。
            volume_values: C 序体素读数（长度等于网格体素数）。
        """
        if request.pose not in self._poses:
            raise KeyError(f"未登记的位姿版本: {request.pose}")
        values_in = np.asarray(volume_values, dtype=np.float64)
        if values_in.shape != (self.grid.nvoxel,):
            raise ValueError(
                f"体素读数长度 {values_in.shape} 与网格 {self.grid.nvoxel} 不一致"
            )
        if len(request.weights) != len(self._order):
            raise ValueError(
                f"权重数 {len(request.weights)} 与射线数 {len(self._order)} 不一致"
            )
        masked = masked_flat_set(self.grid, request.masked)

        evidences: list[RayEvidence] = []
        outputs = np.zeros(len(self._order), dtype=np.float64)
        for i, ray_id in enumerate(self._order):
            spec = self._rays[ray_id]
            topo = self.topology_for(request.pose, ray_id)
            ev = build_evidence(
                grid=self.grid,
                topology=topo,
                ray_index=i,
                masked_flat=masked,
                dead_intervals=spec.dead_intervals,
                weight=request.weights[i],
                mode=request.mode,
                coverage_threshold=request.coverage_ratio,
            )
            evidences.append(ev)
            if not ev.delivered:
                continue
            integral = 0.0
            for interval in ev.evidenced_intervals:
                integral += interval.length * float(values_in[interval.voxel])
            if request.mode == "mean":
                integral /= ev.evidenced_length
            outputs[i] = ev.weight * integral

        return ProjectionResult(
            grid=self.grid,
            request=request,
            rays=[self._rays[r] for r in self._order],
            evidences=evidences,
            values=outputs,
            grid_revision=self.grid.revision,
        )

    def matrix_row(self, result: ProjectionResult, ray_index: int) -> np.ndarray:
        """按冻结结果重建单条前向矩阵行（稀疏概念下的稠密表示）。

        供校验伴随一致性使用；全阵列矩阵从不整体驻留。
        """
        row = np.zeros(self.grid.nvoxel, dtype=np.float64)
        ev = result.evidences[ray_index]
        for voxel in range(self.grid.nvoxel):
            row[voxel] = forward_coefficient(ev, voxel)
        return row
