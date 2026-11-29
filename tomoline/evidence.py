"""请求语义：体素屏蔽、探测器失效、读数权重与覆盖判定。

三类事实严格区分（对应交换约定与运营要求）：

* **体素屏蔽**（``masked``）：把该体素整段移出标称支持，
  未屏蔽路径长度与有证据路径长度都不包含它。
* **确认读数为零**（请求权重为 0）：射线几何照常交付，
  读数与伴随贡献为 0，但覆盖、路径长度照常登记。
* **探测器失效**（射线的 ``dead_intervals``，半开）：
  只扣除失效那段的证据，几何路径仍计入未屏蔽长度。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import enum
from typing import Sequence

import numpy as np

from .geometry import Grid3D, RayTopology, Segment


class RayStatus(enum.Enum):
    """单条射线在一次请求中的资格结论。"""

    #: 通过覆盖门槛，可以计入损失并参与伴随。
    DELIVERED = "delivered"
    #: 标称支持为空（网格外/仅切触/窗口无交集）：不交付、不伴随。
    EMPTY_SUPPORT = "empty_support"
    #: 有标称支持但有证据/标称低于请求门槛：不交付、不伴随。
    INSUFFICIENT_COVERAGE = "insufficient_coverage"


@dataclass(frozen=True)
class Request:
    """一次前向请求。

    Args:
        pose: 位姿版本名（由 :class:`~tomoline.projector.Projector` 登记）。
        masked: 被屏蔽体素的 ``[x, y, z]`` 列表。
        weights: 每条射线一个读数权重，乘在读口值上；``0.0`` 表示
            确认读数为零（区别于屏蔽与失效）。
        mode: ``"sum"`` 给实测线积分；``"mean"`` 再除以实际有证据长度。
        coverage_ratio: 最低覆盖门槛，有证据/标称低于它则不交付。
    """

    pose: str
    masked: Sequence[Sequence[int]] = field(default_factory=list)
    weights: Sequence[float] = field(default_factory=tuple)
    mode: str = "sum"
    coverage_ratio: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("sum", "mean"):
            raise ValueError("mode 只能是 'sum' 或 'mean'")
        if not 0.0 <= float(self.coverage_ratio) <= 1.0:
            raise ValueError("coverage_ratio 必须落在 [0, 1]")


@dataclass(frozen=True)
class EvidenceInterval:
    """一个真正有证据的分段（已剔除屏蔽体素与探测器失效段）。"""

    voxel: int
    t0: float
    t1: float

    @property
    def length(self) -> float:
        return self.t1 - self.t0


@dataclass(frozen=True)
class RayEvidence:
    """单条射线在一次请求中的完整计量结果。"""

    ray_index: int
    status: RayStatus
    nominal_length: float
    unmasked_length: float
    evidenced_length: float
    coverage: float
    weight: float
    coefficient: float
    #: 未屏蔽的几何分段（屏蔽体素整段不在其中）。
    unmasked_segments: tuple[Segment, ...]
    #: 真正有证据的分段（未屏蔽且不在探测器失效区间内）。
    evidenced_intervals: tuple[EvidenceInterval, ...]

    @property
    def delivered(self) -> bool:
        return self.status is RayStatus.DELIVERED


def _clip_segment(
    seg: Segment, dead_intervals: Sequence[Sequence[float]]
) -> tuple[tuple[float, float], ...]:
    """在单个体素分段内扣除半开失效区间，返回剩余半开区间。"""
    remaining: list[tuple[float, float]] = [(seg.t0, seg.t1)]
    for raw in dead_intervals:
        c0, c1 = float(raw[0]), float(raw[1])
        if c1 <= c0:
            raise ValueError("失效区间必须满足上界 > 下界")
        updated: list[tuple[float, float]] = []
        for a0, a1 in remaining:
            if c1 <= a0 or c0 >= a1:
                updated.append((a0, a1))
                continue
            if c0 > a0:
                updated.append((a0, min(c0, a1)))
            if c1 < a1:
                updated.append((max(c1, a0), a1))
        remaining = updated
    return tuple((a, b) for a, b in remaining if b > a)


def build_evidence(
    grid: Grid3D,
    topology: RayTopology,
    ray_index: int,
    masked_flat: frozenset[int],
    dead_intervals: Sequence[Sequence[float]],
    weight: float,
    mode: str,
    coverage_threshold: float,
) -> RayEvidence:
    """对一条射线应用一次请求的全部事实，得到计量与资格结论。

    伴随所需的一切（有效区间、权重、归一化）都保存在返回值中，
    后续伴随只允许按这里真实交付的内容解释残差。
    """
    unmasked_segments = tuple(
        seg for seg in topology.segments if seg.voxel not in masked_flat
    )
    nominal = topology.nominal_length
    unmasked = float(sum(seg.length for seg in unmasked_segments))

    evidenced = 0.0
    evidenced_intervals: list[EvidenceInterval] = []
    for seg in unmasked_segments:
        for part0, part1 in _clip_segment(seg, dead_intervals):
            evidenced += part1 - part0
            # 体素归属直接随未屏蔽分段，避免按时间点反查带来的歧义。
            evidenced_intervals.append(
                EvidenceInterval(voxel=seg.voxel, t0=part0, t1=part1)
            )

    if nominal <= 0.0 or unmasked <= 0.0:
        # 网格外/仅切触，或屏蔽清空了全部标称支持：空支持不交付、不伴随。
        status = RayStatus.EMPTY_SUPPORT
        coverage = 0.0
        coefficient = 0.0
    else:
        coverage = evidenced / nominal
        if coverage + 1e-15 < coverage_threshold:
            status = RayStatus.INSUFFICIENT_COVERAGE
            coefficient = 0.0
        else:
            status = RayStatus.DELIVERED
            if mode == "sum":
                coefficient = 1.0
            else:
                # 能交付意味着 evidenced > 0（门槛 0 时 evidenced 可能为 0，
                # 此时 mean 没有可归一化的证据，按不交付处理）。
                if evidenced <= 0.0:
                    status = RayStatus.INSUFFICIENT_COVERAGE
                    coefficient = 0.0
                else:
                    coefficient = 1.0 / evidenced

    return RayEvidence(
        ray_index=ray_index,
        status=status,
        nominal_length=nominal,
        unmasked_length=unmasked,
        evidenced_length=evidenced,
        coverage=coverage,
        weight=float(weight),
        coefficient=coefficient,
        unmasked_segments=unmasked_segments,
        evidenced_intervals=evidenced_intervals,
    )


def masked_flat_set(grid: Grid3D, masked: Sequence[Sequence[int]]) -> frozenset[int]:
    """把 ``[x,y,z]`` 屏蔽列表转成扁平体素编号集合。"""
    return frozenset(grid.flat_id(ijk) for ijk in masked)


def forward_coefficient(evidence: RayEvidence, voxel: int) -> float:
    """前向矩阵单个非零元：权重 × 归一化 × 该体素有证据长度。

    未交付射线恒为 0；屏蔽体素与失效段没有证据，贡献也是 0。
    """
    if evidence.status is not RayStatus.DELIVERED:
        return 0.0
    length = 0.0
    for interval in evidence.evidenced_intervals:
        if interval.voxel == voxel:
            length += interval.length
    return evidence.weight * evidence.coefficient * length
