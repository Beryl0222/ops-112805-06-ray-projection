"""独立密集采样参考实现与生产分段实现的交叉模糊测试。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import unittest

from reference_sampler import fuzz_adjoint


class FuzzAdjointTest(unittest.TestCase):
    def test_random_grids_and_requests(self):
        # 40 组随机非等距网格、随机位姿/失效/屏蔽/模式，全部通过伴随恒等式。
        fuzz_adjoint(seed=2026, n_cases=40)


if __name__ == "__main__":
    unittest.main()
