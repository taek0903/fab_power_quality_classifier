"""입력 — CSV·COMTRADE 왕복, 재표본화 RMS 보존, 짧은 파일, 채널 매핑"""
import datetime as dt
import os

import numpy as np
import pytest

from conftest import K, VNOM
from pqsvc import io as IO
from pqsvc import synth


def _rms(x):
    return np.sqrt(np.mean(np.asarray(x) ** 2, axis=-1))


# ── CSV ──
@pytest.mark.parametrize("three", [False, True])
def test_csv_roundtrip(tmp_path, three):
    x = synth.step_event(30, 10, 5, 0.5, three_phase=three)
    p = str(tmp_path / "r.csv")
    IO.write_csv(p, x * K, 3840.0)
    w = IO.read_csv(p, v_nominal_rms=VNOM)
    assert w.three_phase == three
    assert w.fs == 3840.0 and abs(w.fs_orig - 3840.0) < 1e-6
    np.testing.assert_allclose(w.x, x, atol=1e-6)
    assert len(w.sha256) == 64
    assert w.meta()["v_nominal_rms"] == VNOM


def test_csv_column_mapping(tmp_path):
    x = synth.step_event(30, three_phase=True) * K
    import pandas as pd
    p = str(tmp_path / "m.csv")
    pd.DataFrame({"t": np.arange(x.shape[1]) / 3840, "U1": x[0], "U2": x[1], "U3": x[2]}).to_csv(p, index=False)
    cfg = IO.load_channel_config()
    cfg["csv"] = {"time": "t", "single": ["v"], "three": {"a": "U1", "b": "U2", "c": "U3"}}
    w = IO.read_csv(p, cfg=cfg, v_nominal_rms=VNOM)
    assert w.three_phase and w.channels == {"a": "U1", "b": "U2", "c": "U3"}


def test_csv_units_pu_and_fs_without_time(tmp_path):
    x = synth.step_event(20)
    import pandas as pd
    p = str(tmp_path / "pu.csv")
    pd.DataFrame({"v": x}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="샘플링 주파수"):
        IO.read_csv(p, units="pu")
    w = IO.read_csv(p, units="pu", fs=3840.0)
    np.testing.assert_allclose(w.x, x, atol=1e-9)


@pytest.mark.parametrize("fs_in", [10000.0, 7680.0, 12800.0, 2000.0 * 3])
def test_resample_preserves_rms(tmp_path, fs_in):
    """원래 fs 로 만든 정현파 → 3,840 Hz 재표본화 후 실효값 보존 (0.2 % 이내)"""
    n = int(fs_in * 0.5)
    t = np.arange(n) / fs_in
    v = VNOM * np.sqrt(2) * np.sin(2 * np.pi * 60 * t)
    p = str(tmp_path / "f.csv")
    import pandas as pd
    pd.DataFrame({"time": t, "v": v}).to_csv(p, index=False)
    w = IO.read_csv(p, v_nominal_rms=VNOM)
    assert w.fs == 3840.0
    cyc = (w.n // 64) * 64
    assert abs(_rms(w.x[:cyc]) * np.sqrt(2) - 1.0) < 2e-3
    assert abs(w.n / w.fs - (n - 1) / fs_in) < 1 / 3840


def test_short_files(tmp_path):
    # 3상 15주기 → 단상 판정만 (이유 남김)
    x = synth.step_event(15, 5, 3, 0.5, three_phase=True)
    p = str(tmp_path / "s.csv"); IO.write_csv(p, x * K, 3840.0)
    w = IO.read_csv(p, v_nominal_rms=VNOM)
    assert w.three_phase and not w.three_phase_ok
    assert any("20주기" in s for s in w.notes)
    # 5주기 → 거부
    x = synth.step_event(5, 1, 1, 0.5)
    p = str(tmp_path / "s2.csv"); IO.write_csv(p, x * K, 3840.0)
    with pytest.raises(ValueError, match="너무 짧"):
        IO.read_csv(p, v_nominal_rms=VNOM)


def test_nan_rejected(tmp_path):
    x = synth.step_event(20) * K
    x[100] = np.nan
    p = str(tmp_path / "n.csv"); IO.write_csv(p, x, 3840.0)
    with pytest.raises(ValueError, match="NaN"):
        IO.read_csv(p, v_nominal_rms=VNOM)


# ── COMTRADE ──
@pytest.mark.parametrize("ft", ["ASCII", "BINARY"])
@pytest.mark.parametrize("builtin", [True, False])
@pytest.mark.parametrize("three", [True, False])
def test_comtrade_roundtrip(tmp_path, ft, builtin, three):
    x = synth.step_event(30, 10, 5, 0.4, three_phase=three)
    base = str(tmp_path / "rec")
    start = dt.datetime(2026, 3, 4, 5, 6, 7, 890000)
    IO.write_comtrade(base, x * K, 3840.0, ft=ft, start=start)
    w = IO.read_comtrade(base + ".cfg", base + ".dat", v_nominal_rms=VNOM, builtin=builtin)
    assert w.three_phase == three
    assert w.fmt == "comtrade-" + ft.lower()
    assert w.f0 == 60.0 and abs(w.fs_orig - 3840.0) < 1e-3
    tol = 1e-5 if ft == "ASCII" else 1.0 / 32000 * 1.5      # 16비트 양자화
    np.testing.assert_allclose(w.x, x, atol=tol)
    assert w.start_time == start
    if three:
        assert w.channels == {"a": "VA", "b": "VB", "c": "VC"}


def test_comtrade_resampled_and_kv(tmp_path):
    """다른 fs(9,600 Hz)·kV 단위 채널도 3,840 Hz·pu 로 맞춘다"""
    fs = 9600.0
    t = np.arange(int(fs * 0.5)) / fs
    ph = np.array([0, -2 * np.pi / 3, 2 * np.pi / 3])
    vk = 22.9 / np.sqrt(3) * np.sqrt(2) * np.sin(2 * np.pi * 60 * t + ph[:, None])   # kV
    base = str(tmp_path / "kv")
    IO.write_comtrade(base, vk, fs, ft="ASCII")
    txt = open(base + ".cfg", encoding="ascii").read().replace(",V,", ",kV,")
    open(base + ".cfg", "w", encoding="ascii").write(txt)
    for builtin in (True, False):
        w = IO.read_comtrade(base + ".cfg", base + ".dat", v_nominal_rms=22900 / np.sqrt(3), builtin=builtin)
        assert w.fs == 3840.0 and w.three_phase
        cyc = (w.n // 64) * 64
        np.testing.assert_allclose(_rms(w.x[:, :cyc]) * np.sqrt(2), 1.0, atol=2e-3)


def test_comtrade_mapping_by_ph_field(tmp_path):
    """채널 이름이 설정에 없으면 ph 필드(A/B/C)로 찾는다"""
    x = synth.step_event(25, three_phase=True)
    base = str(tmp_path / "ph")
    IO.write_comtrade(base, x * K, 3840.0, names=("BUS1_R", "BUS1_S", "BUS1_T"))
    w = IO.read_comtrade(base + ".cfg", base + ".dat", v_nominal_rms=VNOM, builtin=True)
    assert w.channels == {"a": "BUS1_R", "b": "BUS1_S", "c": "BUS1_T"}


def test_read_any_upload_bundle(tmp_path):
    x = synth.step_event(25, three_phase=True)
    base = str(tmp_path / "up")
    IO.write_comtrade(base, x * K, 3840.0, ft="BINARY")
    files = {"UP.CFG": open(base + ".cfg", "rb").read(), "UP.DAT": open(base + ".dat", "rb").read()}
    w = IO.read_any(files, v_nominal_rms=VNOM)
    assert w.three_phase and w.name == "UP.CFG"
    with pytest.raises(ValueError, match=".dat"):
        IO.read_any({"UP.CFG": files["UP.CFG"]}, v_nominal_rms=VNOM)
    with pytest.raises(ValueError):
        IO.read_any({"x.txt": b"1,2"})
