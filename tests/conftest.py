import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

VNOM = 220.0
K = np.sqrt(2) * VNOM          # pu(최댓값 1.0) → V


@pytest.fixture
def th_default():
    """검출 시험용 임계값 (IEEE 1159 분류 수치와 같은 값 — 시험 입력)"""
    return {"sag_pu": 0.9, "swell_pu": 1.1, "interruption_pu": 0.1, "thd_limit": 0.05,
            "min_duration_cycles": 0.5, "guard_z": 3.0}
