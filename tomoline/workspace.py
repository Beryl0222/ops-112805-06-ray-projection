"""受限工作区下的分块前向与分块伴随。

全阵列投影矩阵从不驻留内存。工作区预算只约束本库实际申请的缓冲：
射线按批（ray chunk）处理，体素按子域（voxel tile）读写。
子域切分直接复用 :class:`~tomoline.geometry.RayTopology` 的分段时间
边界，因此一条路径在整域与子域读写中的归属完全一致，拼接后逐位等于
整域结果。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from .evidence import (
    RayEvidence,
    RayStatus,
    Request,
    build_evidence,
    masked_flat_set,
)
from .projector import Projector, ProjectionResult
from .geometry import Segment


class WorkspaceExceeded(RuntimeError):
    """申请的缓冲超过调用方给定的工作区字节预算。"""


class VolumeReader(Protocol):
    """体素子域读取接口：给定扁平体素编号，返回对应读数。"""

    def read(self, voxels: Sequence[int]) -> np.ndarray: ...


class VolumeWriter(Protocol):
    """体素子域写回接口：给定扁平体素编号与同长度缓冲完成累加写回。"""

    def write(self, voxels: Sequence[int], block: np.ndarray) -> None: ...


@dataclass(frozen=True)
class DenseAdapter:
    """对驻留稠密数组的读写适配器（测试与小规模数据使用）。"""

    values: np.ndarray

    def read(self, voxels: Sequence[int]) -> np.ndarray:
        return np.asarray(self.values, dtype=np.float64)[np.asarray(voxels)]


@dataclass
class AccumulatorWriter:
    """把分块伴随结果累加进外部稠密梯度数组。"""

    target: np.ndarray

    def write(self, voxels: Sequence[int], block: np.ndarray) -> None:
        idx = np.asarray(voxels)
        self.target[idx] += block


class Workspace:
    """带字节预算的分块执行器。

    Args:
        projector: 已登记射线与位姿的投影仪。
        workspace_bytes: 工作区上限（字节），覆盖本库创建的所有浮点
            缓冲的同时驻留规模；调用方数据不计入。
        ray_chunk: 每批处理的射线数；缺省按预算自动选取。
        tile_voxels: 每个体素子域允许的最大体素数；缺省按预算自动选取。
    """

    _BYTES_PER_FLOAT64 = 8

    def __init__(
        self,
        projector: Projector,
        workspace_bytes: int,
        ray_chunk: int | None = None,
        tile_voxels: int | None = None,
    ):
        if int(workspace_bytes) <= 0:
            raise ValueError("workspace_bytes 必须为正")
        self.projector = projector
        self.workspace_bytes = int(workspace_bytes)
        n_rays = len(projector.ray_ids)
        nv = projector.grid.nvoxel
        if ray_chunk is None:
            ray_chunk = max(1, min(n_rays, self.workspace_bytes // (64 * self._BYTES_PER_FLOAT64)))
        if tile_voxels is None:
            tile_voxels = max(1, min(nv, self.workspace_bytes // (4 * self._BYTES_PER_FLOAT64)))
        if ray_chunk <= 0 or tile_voxels <= 0:
            raise ValueError("ray_chunk 与 tile_voxels 必须为正")
        self.ray_chunk = int(ray_chunk)
        self.tile_voxels = int(tile_voxels)
        # 同时驻留：输出批、子域读块、子域写块、子域编号块、
        # 以及一批证据区间缓冲（按上限保守计）。
        need = self._BYTES_PER_FLOAT64 * (
            self.ray_chunk
            + 3 * self.tile_voxels
            + self.ray_chunk * self.tile_voxels
        )
        if need > self.workspace_bytes:
            raise WorkspaceExceeded(
                f"分块缓冲约需 {need} 字节，超过工作区 {self.workspace_bytes} 字节；"
                "请调小 ray_chunk/tile_voxels 或提高预算"
            )

    # ------------------------------------------------------------------
    # 前向
    # ------------------------------------------------------------------
    def project(
        self,
        request: Request,
        reader: VolumeReader,
    ) -> ProjectionResult:
        """分块前向：体素读数经 ``reader`` 按子域读取。

        返回的 :class:`ProjectionResult` 与整域
        :meth:`Projector.project` 同构，可直接用于伴随；证据区间在
        逐射线处理中构建，不需要全阵列矩阵。
        """
        if request.pose not in self.projector._poses:  # noqa: SLF001
            raise KeyError(f"未登记的位姿版本: {request.pose}")
        n_rays = len(self.projector.ray_ids)
        if len(request.weights) != n_rays:
            raise ValueError("权重数与射线数不一致")
        masked = masked_flat_set(self.projector.grid, request.masked)
        outputs = np.zeros(n_rays, dtype=np.float64)
        evidences: list[RayEvidence | None] = [None] * n_rays

        for start in range(0, n_rays, self.ray_chunk):
            stop = min(n_rays, start + self.ray_chunk)
            for i in range(start, stop):
                ray_id = self.projector.ray_ids[i]
                spec = self.projector._rays[ray_id]  # noqa: SLF001
                topo = self.projector.topology_for(request.pose, ray_id)
                ev = build_evidence(
                    grid=self.projector.grid,
                    topology=topo,
                    ray_index=i,
                    masked_flat=masked,
                    dead_intervals=spec.dead_intervals,
                    weight=request.weights[i],
                    mode=request.mode,
                    coverage_threshold=request.coverage_ratio,
                )
                evidences[i] = ev
                if not ev.delivered:
                    continue
                # 按体素子域读取；同一证据区间只读取其归属体素一次。
                needed_voxels = sorted({iv.voxel for iv in ev.evidenced_intervals})
                values: dict[int, float] = {}
                for t_start in range(0, len(needed_voxels), self.tile_voxels):
                    block_voxels = needed_voxels[t_start : t_start + self.tile_voxels]
                    block_values = reader.read(block_voxels)
                    for v, x in zip(block_voxels, block_values):
                        values[int(v)] = float(x)
                integral = sum(
                    iv.length * values[iv.voxel] for iv in ev.evidenced_intervals
                )
                if request.mode == "mean":
                    integral /= ev.evidenced_length
                outputs[i] = ev.weight * integral

        return ProjectionResult(
            grid=self.projector.grid,
            request=request,
            rays=[self.projector._rays[r] for r in self.projector.ray_ids],  # noqa: SLF001
            evidences=evidences,  # type: ignore[arg-type]
            values=outputs,
            grid_revision=self.projector.grid.revision,
        )

    # ------------------------------------------------------------------
    # 伴随
    # ------------------------------------------------------------------
    def adjoint(
        self,
        result: ProjectionResult,
        residuals: Sequence[float],
        writer: VolumeWriter,
    ) -> tuple[int, ...]:
        """分块伴随：残差经体素子域累加写回。

        Args:
            result: 由本工作区（或同网格投影仪）产生的冻结前向结果。
            residuals: 与 ``result.delivered_indices`` 对齐的残差。
            writer: 子域写回器。

        Returns:
            本批残差实际落到的物理体素编号（非零梯度体素）。
        """
        residual_vector = np.asarray(residuals, dtype=np.float64)
        delivered = result.delivered_indices
        if residual_vector.shape != (len(delivered),):
            raise ValueError("残差必须与交付射线一一对齐")

        touched: set[int] = set()
        for t_start in range(0, self.projector.grid.nvoxel, self.tile_voxels):
            tile = range(
                t_start,
                min(self.projector.grid.nvoxel, t_start + self.tile_voxels),
            )
            tile_set = set(tile)
            block = np.zeros(len(tile), dtype=np.float64)
            local_index = {v: k for k, v in enumerate(tile)}
            block_nonzero = False
            for local, ray_index in enumerate(delivered):
                ev = result.evidences[ray_index]
                residual = float(residual_vector[local])
                if residual == 0.0 or ev.weight == 0.0:
                    continue
                for interval in ev.evidenced_intervals:
                    if interval.voxel in tile_set:
                        block[local_index[interval.voxel]] += (
                            residual
                            * ev.weight
                            * ev.coefficient
                            * interval.length
                        )
                        block_nonzero = True
            if block_nonzero:
                tile_voxels = list(tile)
                writer.write(tile_voxels, block)
                touched.update(
                    tile_voxels[k] for k in np.flatnonzero(block).tolist()
                )
        return tuple(sorted(touched))

    # ------------------------------------------------------------------
    # 子域一致性工具
    # ------------------------------------------------------------------
    def split_segments_on_tile(
        self, segments: Sequence[Segment], tile_voxels: Sequence[int]
    ) -> list[Segment]:
        """返回落在指定体素子域内的分段（边界点与整域遍历完全一致）。

        子域只按体素编号过滤，不重新计算任何交点，因此同一路径在
        整域与子域上的 ``t`` 边界逐点相同。
        """
        allowed = set(int(v) for v in tile_voxels)
        return [seg for seg in segments if seg.voxel in allowed]
