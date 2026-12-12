"""이벤트 구간 검출"""
import numpy as np
import pytest

from pqsvc import detect as D
from pqsvc import synth

FS = 3840.0


def test_clean_normal_has_no_event(th_default):
    x, _ = synth.record1([0] * 30, snr=None, seed=1)
    assert D.detect(x, th_default) == []


@pytest.mark.parametrize("snr", [40, 25, 20, 15, 12])
def test_noisy_normal_no_false_alarms(th_default, snr):
    """정상 60주기(10 s) × 10개 기록 — 잡음 보정·보호대가 있으면 오검출이 없어야 한다"""
    n_false = sum(len(D.detect(synth.record1([0] * 60, snr=snr, seed=s)[0], th_default)) for s in range(10))
    assert n_false == 0


def test_guard_grows_with_noise(th_default):
    """보호대는 잡음에 따라 커지고, 결과에 기록된다 (실제 검출 기준 = sag_pu − guard)"""
    g = []
    for snr in (40, 15):
        x = synth.step_event(40, 10, 5, 0.5)
        x = x + np.random.default_rng(0).normal(0, np.sqrt(0.5 / 10 ** (snr / 10)), x.shape)
        segs = D.detect(x, th_default)
        assert len(segs) == 1
        g.append(segs[0].guard_pu)
    assert g[0] < 0.01 < g[1] < 0.15


@pytest.mark.parametrize("level,kind", [(0.5, "sag"), (0.05, "interruption"), (1.3, "swell")])
@pytest.mark.parametrize("dur", [1.0, 5.0, 30.0])
def test_step_event_duration_and_depth(th_default, level, kind, dur):
    x = synth.step_event(n_cycles=60, start_cyc=10, dur_cyc=dur, level=level)
    segs = D.detect(x, th_default)
    assert len(segs) == 1
    s = segs[0]
    assert s.kind == kind
    assert abs(s.duration_s(FS) - dur / 60) <= 0.5 / 60           # 반주기 이내
    assert abs(s.start / FS - 10 / 60) <= 0.5 / 60
    if kind == "swell":
        assert abs(s.max_pu - level) < 0.01
    else:
        assert abs(s.retained_pu - level) < 0.01


def test_multiple_events_in_long_record(th_default):
    pattern = [0, 1, 0, 0, 3, 0, 2, 0, 0, 0]
    x, truth = synth.record1(pattern, snr=35, seed=4)
    segs = D.detect(x, th_default)
    found = [s.kind for s in segs]
    assert found == ["sag", "interruption", "swell"]
    for s in segs:                                             # 구간이 정답 창 안에 있다
        assert truth[(s.start + s.end) // 2] != 0


def test_harmonic_segment(th_default):
    x, _ = synth.record1([0, 0, 4, 4, 4, 0, 0], snr=40, seed=2)
    segs = D.detect(x, th_default)
    assert [s.kind for s in segs] == ["harmonic"]
    s = segs[0]
    assert 2 * 640 - 64 <= s.start <= 2 * 640 + 3 * 64 and s.thd > 0.05


def test_three_phase_slg_marks_faulted_phase(th_default):
    x = synth.step_event(40, 10, 6, 0.4, three_phase=True, phases="b")
    segs = D.detect(x, th_default)
    assert len(segs) == 1 and segs[0].kind == "sag" and segs[0].phase == "b"
    assert segs[0].phase_min["a"] > 0.99 and abs(segs[0].phase_min["b"] - 0.4) < 0.01


def test_three_phase_record_from_generators(th_default):
    x, truth = synth.record3([0, 2, 0, 5, 0], snr=35, seed=3)     # 3상 단락, 재폐로
    segs = D.detect(x, th_default)
    assert [s.kind for s in segs] == ["sag", "interruption"]


def test_threshold_from_argument(th_default):
    """임계값은 인자로 받는다 — sag 기준을 0.4 로 내리면 0.5 pu 강하는 검출되지 않는다"""
    x = synth.step_event(40, 10, 5, 0.5)
    th = dict(th_default, sag_pu=0.4)
    assert D.detect(x, th) == []


def test_window_bounds():
    seg = D.Segment(start=1000, end=1200, kind="sag", phase="v", retained_pu=0.5, max_pu=1.0)
    s, e = D.window(seg, 5000, 10)
    assert e - s == 640 and s <= 1000 and e >= 1200
    s, e = D.window(seg, 5000, 20, lead_cycles=2)
    assert (s, e) == (1000 - 128, 1000 - 128 + 1280)
    assert D.window(seg, 500, 10) == (0, 500)                   # 기록이 창보다 짧음
    long = D.Segment(start=100, end=4000, kind="sag", phase="v", retained_pu=0.5, max_pu=1.0)
    assert D.window(long, 5000, 10) == (36, 676)
    edge = D.Segment(start=4900, end=4990, kind="sag", phase="v", retained_pu=0.5, max_pu=1.0)
    assert D.window(edge, 5000, 10) == (4360, 5000)
