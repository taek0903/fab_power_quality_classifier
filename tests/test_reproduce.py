"""재현 — 연구 코드와 결과가 같아야 한다.

- features.extract(반주기) == adaptive_rule.extract7
- ieee1159_default 임계값 == 연구 코드 상수
- 프로파일을 받는 규칙(pqsvc.rules) == 연구 코드 규칙 (레이블·근거 문장까지)
- 정확도 회귀: 적응 규칙(z=3) 20 dB 정확도가 results/adaptive_sweep.csv 와 ±0.01
"""
import numpy as np
import pandas as pd
import pytest

import adaptive_rule as AR
import baseline
import cause_rule as CR
import features
import features3 as F3
import pq3_signal as S3
import pq_signal as S1
from pqsvc import path as P_
from pqsvc import profile as P
from pqsvc import rules as R

TH = P.load_profile("ieee1159_default").classification.thresholds()


def test_profile_matches_research_constants():
    assert TH["sag_pu"] == baseline.TH_SAG == CR.TH_SAG
    assert TH["swell_pu"] == baseline.TH_SWELL == CR.TH_SWELL
    assert TH["interruption_pu"] == baseline.TH_INTERRUPT == CR.TH_INT
    assert TH["thd_limit"] == baseline.TH_THD == CR.TH_THD
    assert TH["guard_z"] == 3.0


@pytest.mark.parametrize("snr", [40, 20, 10])
def test_extract7_equals_features_extract(snr):
    X, _ = S1.make_dataset(8, snr, seed=5)          # 클래스당 8개 = 40개
    for s in X:
        np.testing.assert_allclose(AR.extract7(s), features.extract(s, window=features.SPC // 2),
                                   rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("snr", [40, 22, 15, 10, 5])
@pytest.mark.parametrize("mode", ["fixed", "thd", "adaptive"])
def test_single_rule_equals_research(snr, mode):
    X, _ = S1.make_dataset(60, snr, seed=1)
    A = [AR.extract_adaptive(s) for s in X]
    for a in A:
        assert R.classify_single(a, TH, mode) == AR.classify(a, mode, 3.0)
    if mode == "fixed":
        ours = np.array([R.classify_single(a, TH, "fixed")[0] for a in A])
        np.testing.assert_array_equal(ours, baseline.predict(AR.extract7_all(X)))


@pytest.mark.parametrize("snr", [40, 20, 15, 10])
def test_cause_rule_equals_research(snr):
    X, _ = S3.make_dataset(25, snr, seed=2)
    for v in X:
        d = F3.extract3(v, TH["guard_z"])
        assert R.classify_cause(d, TH) == CR.classify(d)


def test_adaptive_accuracy_regression_20db():
    ref = pd.read_csv(P_("results", "adaptive_sweep.csv")).set_index("snr")
    X, y = S1.make_dataset(400, 20, seed=1)          # exp_adaptive.py 와 같은 데이터
    pred = np.array([R.classify_single(AR.extract_adaptive(s), TH, "adaptive")[0] for s in X])
    acc = float((pred == y).mean())
    assert abs(acc - ref.loc[20, "adaptive_z3"]) <= 0.01, (acc, ref.loc[20, "adaptive_z3"])


def test_cause_rule_accuracy_regression_20db():
    ref = pd.read_csv(P_("results", "cause_sweep.csv")).set_index("snr")
    X, y = S3.make_dataset(200, 20, seed=2)          # exp_cause.py 와 같은 데이터
    pred = np.array([R.classify_cause(F3.extract3(v, 3.0), TH)[0] for v in X])
    acc = float((pred == y).mean())
    assert abs(acc - ref.loc[20, "rule"]) <= 0.01, (acc, ref.loc[20, "rule"])


def test_changed_threshold_changes_rule():
    """프로파일 임계값이 실제로 판정에 쓰인다 — sag 기준을 0.5 로 내리면 0.7 pu 강하는 정상"""
    rng = np.random.default_rng(0)
    t = np.arange(S1.N) / S1.FS
    sig = np.where((t > 0.03) & (t < 0.08), 0.7, 1.0) * np.sin(2 * np.pi * 60 * t) + rng.normal(0, 1e-3, S1.N)
    a = AR.extract_adaptive(sig)
    assert R.classify_single(a, TH)[0] == R.LABEL["sag"]
    assert R.classify_single(a, dict(TH, sag_pu=0.5))[0] == R.LABEL["normal"]
