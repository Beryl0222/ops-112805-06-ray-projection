"""网格与射线网格相交的几何核心。

边界约定（对应 ``exchange.md``）：

* 每条轴的边界严格升序，体素 k 占据半开区间 ``[b[k], b[k+1])``。
* 射线由原点与单位方向给出，以沿单位方向的标量距离 ``t`` 参数化。
* 射线与内面共线时归属高侧体素；出口处截断；单个触点不产生长度。
* 多根轴在同一参数处穿越网格角时，该瞬间不产生任何正长度分段，
  因而斜穿格角的归属稳定、可复现。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

# 零方向分量判定：交换资料里平行轴的分量就是精确的 0.0。
_PARALLEL_EPS = 0.0
# 同点事件归并的相对尺度。
_TIE_RTOL = 1e-12
_TIE_ATOL = 1e-12


@dataclass(frozen=True)
class Segment:
    """射线在单个体素内的一个分段。

    Attributes:
        voxel: C 序扁平体素编号（x 最慢、z 最快）。
        t0: 分段入口距离参数（含）。
        t1: 分段出口距离参数（不含），``t1 - t0`` 即几何长度。
    """

    voxel: int
    t0: float
    t1: float

    @property
    def length(self) -> float:
        return self.t1 - self.t0


class Grid3D:
    """三维非等距体素网格。

    Args:
        axes: 三个升序数组，分别给出 x、y、z 轴的体素边界。
            轴长度为 ``n_i + 1``。
        revision: 网格版本标识。轴边界一旦改变必须使用新版本。
    """

    def __init__(self, axes: Sequence[Sequence[float]], revision: object = "grid-1"):
        if len(axes) != 3:
            raise ValueError("axes 必须包含 x、y、z 三条轴")
        bounds = [np.asarray(a, dtype=np.float64) for a in axes]
        shape = []
        for axis, b in enumerate(bounds):
            if b.ndim != 1 or b.size < 2:
                raise ValueError(f"轴 {axis} 至少需要两个边界")
            if np.any(np.diff(b) <= 0.0):
                raise ValueError(f"轴 {axis} 的边界必须严格升序")
            shape.append(b.size - 1)
        self._bounds = tuple(bounds)
        self._shape = tuple(int(n) for n in shape)
        self.revision = revision
        self._nvoxel = math.prod(self._shape)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self._shape

    @property
    def nvoxel(self) -> int:
        return self._nvoxel

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._bounds

    def flat_id(self, ijk: Sequence[int]) -> int:
        """``[x, y, z]`` 体素编号转 C 序扁平编号。"""
        i, j, k = (int(v) for v in ijk)
        nx, ny, nz = self._shape
        if not (0 <= i < nx and 0 <= j < ny and 0 <= k < nz):
            raise ValueError(f"体素 {ijk} 超出网格 {self._shape}")
        return (i * ny + j) * nz + k

    def unflatten(self, voxel: int) -> tuple[int, int, int]:
        nx, ny, nz = self._shape
        v = int(voxel)
        if not 0 <= v < self._nvoxel:
            raise ValueError(f"扁平体素 {voxel} 超出 [0, {self._nvoxel})")
        i, rem = divmod(v, ny * nz)
        j, k = divmod(rem, nz)
        return i, j, k

    def _axis_index_at(self, axis: int, coordinate: float) -> int:
        """含坐标的半开体素轴下标；坐标恰在内面上时取高侧。"""
        b = self._bounds[axis]
        idx = int(np.searchsorted(b, coordinate, side="right")) - 1
        # 入口可能因浮点得到下边界上的 -0.0 等符号噪声：半开约定下
        # 下外边界（含数值上的微小越界）归属体素 0。
        if idx < 0:
            idx = 0
        # 上外边界上的点不属于任何体素（出口），由调用方先排除。
        if idx == b.size - 1:
            idx = b.size - 2
        return idx

    def traverse(
        self,
        origin: Sequence[float],
        unit_direction: Sequence[float],
        window: Sequence[float],
    ) -> RayTopology:
        """计算一条射线在网格内的全部分段（标称支持，不应用任何屏蔽）。

        Args:
            origin: 射线原点。
            unit_direction: 已归一化的单位方向；长度不接近 1 时报错。
            window: 距离参数半开窗口 ``[t_min, t_max)``，网格外区间被裁掉。

        Returns:
            该位姿下的 :class:`RayTopology`。射线不进入网格（含仅切触）
            时返回空拓扑。
        """
        o = np.asarray(origin, dtype=np.float64)
        d = np.asarray(unit_direction, dtype=np.float64)
        if o.shape != (3,) or d.shape != (3,):
            raise ValueError("origin 与 unit_direction 必须是长度 3 的向量")
        norm = float(np.linalg.norm(d))
        if not np.isfinite(norm) or norm < 1e-12:
            raise ValueError("方向向量不能为零")
        if abs(norm - 1.0) > 1e-10:
            raise ValueError("unit_direction 必须已归一化")
        w0, w1 = float(window[0]), float(window[1])
        if not (w1 > w0):
            raise ValueError("window 必须满足 t_max > t_min")

        t_lo, t_hi = w0, w1
        static_index: list[int | None] = [None, None, None]

        for axis in range(3):
            b = self._bounds[axis]
            if d[axis] == _PARALLEL_EPS:
                # 平行轴：原点坐标必须落在半开网格内，否则永不相交。
                if not (b[0] <= o[axis] < b[-1]):
                    return RayTopology.empty(o, d, (w0, w1))
                static_index[axis] = self._axis_index_at(axis, float(o[axis]))
                continue
            t_first = (b[0] - o[axis]) / d[axis]
            t_last = (b[-1] - o[axis]) / d[axis]
            t_enter, t_exit = (t_first, t_last) if t_first < t_last else (t_last, t_first)
            t_lo = max(t_lo, t_enter)
            t_hi = min(t_hi, t_exit)

        if not t_hi > t_lo:
            # 空区间或单触点：半开约定下不贡献长度。
            return RayTopology.empty(o, d, (w0, w1))

        # 入口体素：半开区间 + 内面归高侧。
        indices = [0, 0, 0]
        entry = o + d * t_lo
        for axis in range(3):
            if static_index[axis] is not None:
                indices[axis] = static_index[axis]
            else:
                indices[axis] = self._axis_index_at(axis, float(entry[axis]))

        events: list[tuple[float, int]] = []
        for axis in range(3):
            if static_index[axis] is not None:
                continue
            b = self._bounds[axis]
            # 仅严格位于有效区间内部的内面才需要切分；端点上的面只
            # 产生零长度分段，直接忽略。
            ts = (b[1:-1] - o[axis]) / d[axis]
            for t in ts:
                if t_lo < t < t_hi:
                    events.append((float(t), axis))

        segments: list[Segment] = []
        nx, ny, nz = self._shape

        def flat(i: int, j: int, k: int) -> int:
            return (i * ny + j) * nz + k

        if not events:
            segments.append(Segment(flat(*indices), t_lo, t_hi))
        else:
            events.sort(key=lambda pair: pair[0])
            # 同参数事件（网格角/共面）归并，中间瞬间不产生正长度分段。
            scale = max(1.0, abs(t_lo), abs(t_hi))
            tol = _TIE_RTOL * scale + _TIE_ATOL
            groups: list[list[tuple[float, int]]] = [[events[0]]]
            for ev in events[1:]:
                if ev[0] - groups[-1][0][0] <= tol:
                    groups[-1].append(ev)
                else:
                    groups.append([ev])

            cursor = t_lo
            for group in groups:
                t_next = group[0][0]
                if t_next > cursor:
                    segments.append(Segment(flat(*indices), cursor, t_next))
                # 网格角处可能多轴同参数穿越：每个轴必须按自己的方向
                # 符号步进，不能共用首个事件轴的符号。
                for _, axis in group:
                    step = 1 if d[axis] > 0.0 else -1
                    indices[axis] += step
                cursor = t_next
                if not (0 <= indices[0] < nx and 0 <= indices[1] < ny and 0 <= indices[2] < nz):
                    raise RuntimeError("射线遍历越过网格边界，事件归并逻辑有误")
            if t_hi > cursor:
                segments.append(Segment(flat(*indices), cursor, t_hi))

        return RayTopology(
            origin=tuple(float(v) for v in o),
            direction=tuple(float(v) for v in d),
            window=(w0, w1),
            segments=tuple(segments),
            t_enter=t_lo,
            t_exit=t_hi,
        )


class RayTopology:
    """单条射线在固定网格、固定位姿下的分段表。

    拓扑只依赖网格版本与射线位姿（原点、单位方向、窗口），
    与读数权重、体素屏蔽、探测器失效区间均无关，可被多个请求重用。
    """

    def __init__(
        self,
        origin: tuple[float, float, float],
        direction: tuple[float, float, float],
        window: tuple[float, float],
        segments: tuple[Segment, ...],
        t_enter: float,
        t_exit: float,
    ):
        self.origin = origin
        self.direction = direction
        self.window = window
        self.segments = segments
        self.t_enter = t_enter
        self.t_exit = t_exit

    @classmethod
    def empty(
        cls,
        origin: np.ndarray,
        direction: np.ndarray,
        window: tuple[float, float],
    ) -> "RayTopology":
        return cls(
            origin=tuple(float(v) for v in origin),
            direction=tuple(float(v) for v in direction),
            window=window,
            segments=(),
            t_enter=np.nan,
            t_exit=np.nan,
        )

    @property
    def nominal_length(self) -> float:
        """标称支持长度：网格内、窗口内的总几何长度（屏蔽前）。"""
        return float(sum(seg.length for seg in self.segments))

    @property
    def voxels(self) -> tuple[int, ...]:
        """该射线名义穿过的全部体素（按遍历顺序，可能重复则去重）。"""
        seen: list[int] = []
        for seg in self.segments:
            if not seen or seen[-1] != seg.voxel:
                seen.append(seg.voxel)
        return tuple(seen)
