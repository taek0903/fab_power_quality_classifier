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


@pytest.fixture(scope="session")
def trained_model_dir(tmp_path_factory):
    """학습된 모델 폴더. models/ 에 있으면 그것, 없으면(CI 등) 임시 폴더에 학습한다 (약 20초)."""
    from pqsvc import models
    if os.path.exists(os.path.join(models.MODEL_DIR, "metadata.json")):
        return models.MODEL_DIR
    d = str(tmp_path_factory.mktemp("models"))
    models.train(d, validate=False)
    return d


@pytest.fixture(scope="session")
def trained_models(trained_model_dir):
    from pqsvc import models
    return models.load(trained_model_dir)


@pytest.fixture(scope="session")
def ctx(trained_models):
    """기본 프로파일·설비 구성·조치 목록"""
    from pqsvc import judge, profile, units
    prof = profile.load_profile("ieee1159_default")
    return {"models": trained_models, "profile": prof, "emap": units.load(prof), "catalog": judge.load_catalog()}
