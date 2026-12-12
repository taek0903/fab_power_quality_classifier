"""입력 — CSV / COMTRADE(IEEE C37.111) 읽기와 표준화.

표준화 결과
  x      : pu 파형. 단상 (n,) / 3상 (3, n). 정격 정현파 최댓값 = 1.0 pu (연구 코드와 같은 정의)
  fs     : 64 × f0 [Hz] — 60 Hz 면 3,840 Hz. 연구 코드의 SPC=64 와 맞춘다
  meta   : 원래 샘플링 주파수, 계통 주파수, 정격 전압, 채널 매핑, 파일 해시

COMTRADE 는 `comtrade` 패키지가 있으면 그것을 쓰고, 없거나 builtin=True 면 아래의 최소 파서를 쓴다.
최소 파서는 1991/1999 형식의 ASCII·BINARY(16비트)만 다룬다.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io as _io
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml

from . import path as _p

SPC = 64                       # 연구 코드의 한 주기 샘플 수 (features.SPC)
CYC_SINGLE = 10                # 단상 판정 창 (pq_signal.N_CYCLES)
CYC_THREE = 20                 # 3상 판정 창 (pq3_signal.N_CYCLES)
DEFAULT_CHANNELS = _p("config", "channels.yaml")


@dataclass
class Waveform:
    x: np.ndarray                         # pu, 단상 (n,) / 3상 (3, n)
    fs: float                             # 표준화 후 샘플링 주파수 = 64·f0
    f0: float
    fs_orig: float
    v_nominal_rms: float
    three_phase: bool
    name: str
    sha256: str
    fmt: str                              # csv / comtrade-ascii / comtrade-binary
    channels: dict = field(default_factory=dict)   # 상 → 원래 채널 이름
    start_time: dt.datetime | None = None
    notes: list = field(default_factory=list)      # 처리 중 남길 이유 (짧은 파일 등)

    @property
    def n(self) -> int:
        return self.x.shape[-1]

    @property
    def n_cycles(self) -> float:
        return self.n / SPC

    @property
    def three_phase_ok(self) -> bool:
        """3상 원인 판정 가능 여부 — 20주기 이상"""
        return self.three_phase and self.n >= CYC_THREE * SPC

    def meta(self) -> dict:
        return {"name": self.name, "sha256": self.sha256, "format": self.fmt,
                "three_phase": self.three_phase, "fs_orig": self.fs_orig, "fs": self.fs,
                "f0": self.f0, "v_nominal_rms": self.v_nominal_rms, "channels": self.channels,
                "n_samples": self.n, "duration_s": self.n / self.fs,
                "start_time": self.start_time.isoformat() if self.start_time else None,
                "notes": list(self.notes)}


def load_channel_config(path: str | None = None) -> dict:
    with open(path or DEFAULT_CHANNELS, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def sha256_bytes(*blobs: bytes) -> str:
    h = hashlib.sha256()
    for b in blobs:
        h.update(b)
    return h.hexdigest()


# ── 표준화 ──────────────────────────────────────────────────
def resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """선형 보간 재표본화 (monitor.core.to_pu 와 같은 방식). 시작 시각은 0 으로 맞춘다."""
    x = np.asarray(x, float)
    if abs(fs_in - fs_out) < 1e-9:
        return x.copy()
    t_in = np.arange(x.shape[-1]) / fs_in
    t_out = np.arange(int(np.floor(t_in[-1] * fs_out + 1e-9)) + 1) / fs_out
    if x.ndim == 1:
        return np.interp(t_out, t_in, x)
    return np.array([np.interp(t_out, t_in, r) for r in x])


def standardize(raw: np.ndarray, fs_in: float, f0: float, v_nominal_rms: float, units: str = "volt"):
    """원시 파형 → (pu 파형, 표준 fs). units='pu' 면 이미 최댓값 1.0 기준."""
    if units not in ("volt", "pu"):
        raise ValueError(f"units 는 volt 또는 pu 여야 합니다 (받은 값: {units})")
    if units == "volt":
        if not v_nominal_rms or v_nominal_rms <= 0:
            raise ValueError("정격 전압(v_nominal_rms)이 필요합니다")
        raw = np.asarray(raw, float) / (np.sqrt(2) * v_nominal_rms)
    fs = SPC * f0
    x = resample(raw, fs_in, fs)
    if np.isnan(x).any():
        raise ValueError("빈 값(NaN)이 있습니다. 보간하지 않고 멈춥니다")
    return x, fs


def _finish(raw, fs_in, f0, vnom, units, name, sha, fmt, channels, start, three):
    x, fs = standardize(raw, fs_in, f0, vnom, units)
    w = Waveform(x=x, fs=fs, f0=f0, fs_orig=float(fs_in), v_nominal_rms=float(vnom) if vnom else 0.0,
                 three_phase=three, name=name, sha256=sha, fmt=fmt, channels=channels, start_time=start)
    if w.n < CYC_SINGLE * SPC:
        raise ValueError(f"파일이 너무 짧습니다: {w.n_cycles:.1f}주기. 판정에는 최소 {CYC_SINGLE}주기가 필요합니다")
    if three and not w.three_phase_ok:
        w.notes.append(f"3상 원인 판정 생략 — 길이 {w.n_cycles:.1f}주기 < 최소 {CYC_THREE}주기. 단상 판정만 합니다")
    return w


# ── CSV ────────────────────────────────────────────────────
def read_csv(src, name: str | None = None, cfg: dict | None = None, v_nominal_rms: float | None = None,
             f0: float | None = None, fs: float | None = None, units: str | None = None) -> Waveform:
    """CSV → Waveform. src 는 경로 또는 bytes.
    열: time, va, vb, vc (3상) 또는 time, v (단상). 이름은 channels.yaml 의 csv 절로 바꾼다."""
    cfg = cfg or load_channel_config()
    d, c = cfg.get("defaults", {}), cfg.get("csv", {})
    blob = src if isinstance(src, (bytes, bytearray)) else open(src, "rb").read()
    name = name or (os.path.basename(src) if isinstance(src, str) else "upload.csv")
    df = pd.read_csv(_io.BytesIO(blob))
    df.columns = [str(k).strip() for k in df.columns]
    f0 = float(f0 or d.get("f0", 60))
    vnom = v_nominal_rms if v_nominal_rms is not None else d.get("v_nominal_rms")
    units = units or d.get("units", "volt")

    tcol = c.get("time", "time")
    if tcol in df.columns:
        t = df[tcol].to_numpy(float)
        dtm = np.diff(t)
        if len(dtm) == 0 or np.any(dtm <= 0):
            raise ValueError(f"'{tcol}' 열이 증가하지 않습니다")
        fs_in = float(1.0 / np.median(dtm))
    else:
        fs_in = fs or d.get("fs")
        if not fs_in:
            raise ValueError(f"시간 열 '{tcol}'이 없고 샘플링 주파수(fs)도 주어지지 않았습니다")
    fs_in = float(fs or fs_in)

    three = c.get("three", {"a": "va", "b": "vb", "c": "vc"})
    if all(three[p] in df.columns for p in "abc"):
        raw = df[[three[p] for p in "abc"]].to_numpy(float).T
        ch = {p: three[p] for p in "abc"}
        is3 = True
    else:
        col = next((k for k in c.get("single", ["v"]) if k in df.columns), None)
        if col is None:
            nums = [k for k in df.select_dtypes("number").columns if k != tcol]
            if not nums:
                raise ValueError("전압 열을 찾지 못했습니다 (channels.yaml 의 csv 절 확인)")
            col = nums[0]
        raw = df[col].to_numpy(float)
        ch = {"v": col}
        is3 = False
    return _finish(raw, fs_in, f0, vnom, units, name, sha256_bytes(blob), "csv", ch, None, is3)


def write_csv(path: str, x_volt: np.ndarray, fs: float):
    """예시·테스트용 CSV 쓰기 (단상 (n,) / 3상 (3, n))."""
    t = np.arange(x_volt.shape[-1]) / fs
    if x_volt.ndim == 1:
        pd.DataFrame({"time": t, "v": x_volt}).to_csv(path, index=False)
    else:
        pd.DataFrame({"time": t, "va": x_volt[0], "vb": x_volt[1], "vc": x_volt[2]}).to_csv(path, index=False)


# ── COMTRADE 최소 파서 ─────────────────────────────────────
@dataclass
class _Analog:
    name: str
    ph: str
    unit: str
    a: float
    b: float
    primary: float = 1.0
    secondary: float = 1.0
    ps: str = "P"


def _parse_ts(s: str) -> dt.datetime | None:
    s = s.strip()
    for fmt in ("%d/%m/%Y,%H:%M:%S.%f", "%m/%d/%Y,%H:%M:%S.%f", "%d/%m/%Y,%H:%M:%S"):
        try:
            return dt.datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def parse_cfg(text: str) -> dict:
    lines = [ln.strip() for ln in text.replace("\r", "").split("\n")]
    lines = [ln for ln in lines if ln != ""]
    i = 0
    head = lines[i].split(","); i += 1
    rev = head[2].strip() if len(head) > 2 else "1991"
    tt = lines[i].split(","); i += 1
    n_a = int(tt[1].strip().rstrip("Aa")); n_d = int(tt[2].strip().rstrip("Dd"))
    analogs = []
    for _ in range(n_a):
        f = [s.strip() for s in lines[i].split(",")]; i += 1
        a = _Analog(name=f[1], ph=f[2], unit=f[4], a=float(f[5]), b=float(f[6]))
        if len(f) >= 13:
            a.primary, a.secondary, a.ps = float(f[10] or 1), float(f[11] or 1), f[12] or "P"
        analogs.append(a)
    i += n_d
    lf = float(lines[i]); i += 1
    nrates = int(lines[i]); i += 1
    rates = []
    for _ in range(max(nrates, 1)):
        f = lines[i].split(","); i += 1
        rates.append((float(f[0]), int(f[1])))
    start = _parse_ts(lines[i]); i += 1
    trig = _parse_ts(lines[i]); i += 1
    ft = lines[i].strip().upper(); i += 1
    return {"rev": rev, "n_a": n_a, "n_d": n_d, "analogs": analogs, "lf": lf, "rates": rates,
            "start": start, "trigger": trig, "ft": ft}


def read_dat(cfg: dict, blob: bytes) -> np.ndarray:
    """→ (n_a, n) 공학 단위 값 (a·x + b)."""
    n_a, n_d = cfg["n_a"], cfg["n_d"]
    if cfg["ft"] == "ASCII":
        rows = np.loadtxt(_io.StringIO(blob.decode("ascii", "replace")), delimiter=",", ndmin=2)
        raw = rows[:, 2:2 + n_a].T
    elif cfg["ft"] == "BINARY":
        n_dw = (n_d + 15) // 16
        dtype = np.dtype([("n", "<u4"), ("t", "<u4"), ("a", "<i2", (n_a,)), ("d", "<u2", (n_dw,))])
        rec = np.frombuffer(blob[: len(blob) // dtype.itemsize * dtype.itemsize], dtype=dtype)
        raw = rec["a"].T.astype(float)
    else:
        raise ValueError(f"지원하지 않는 COMTRADE 형식입니다: {cfg['ft']} (ASCII·BINARY 만)")
    a = np.array([c.a for c in cfg["analogs"]])[:, None]
    b = np.array([c.b for c in cfg["analogs"]])[:, None]
    return raw * a + b


def _unit_scale(unit: str) -> float | None:
    u = unit.strip().lower()
    return {"v": 1.0, "kv": 1e3, "mv": 1e-3}.get(u)


def _map_phases(names, phs, units, cmap):
    """채널 이름(우선) → ph 필드 순으로 a/b/c 를 찾는다. 전압 채널만."""
    want = {p: {s.strip().upper() for s in cmap.get(p, [])} for p in "abc"}
    volt = [i for i, u in enumerate(units) if _unit_scale(u) is not None]
    out = {}
    for p in "abc":
        hit = [i for i in volt if names[i].strip().upper() in want[p]]
        if not hit:
            hit = [i for i in volt if phs[i].strip().upper() in (p.upper(), p.upper() + "N")]
        if hit:
            out[p] = hit[0]
    return out, volt


def read_comtrade(cfg_src, dat_src, name: str | None = None, cfg: dict | None = None,
                  v_nominal_rms: float | None = None, units: str | None = None,
                  builtin: bool = False) -> Waveform:
    """COMTRADE .cfg + .dat → Waveform. src 는 경로 또는 bytes."""
    ccfg = cfg or load_channel_config()
    d = ccfg.get("defaults", {})
    cfg_blob = cfg_src if isinstance(cfg_src, (bytes, bytearray)) else open(cfg_src, "rb").read()
    dat_blob = dat_src if isinstance(dat_src, (bytes, bytearray)) else open(dat_src, "rb").read()
    name = name or (os.path.basename(cfg_src) if isinstance(cfg_src, str) else "upload.cfg")
    vnom = v_nominal_rms if v_nominal_rms is not None else d.get("v_nominal_rms")
    units = units or d.get("units", "volt")

    parsed = parse_cfg(cfg_blob.decode("latin-1"))
    use_pkg = not builtin
    if use_pkg:
        try:
            import comtrade as _ct
        except ImportError:
            use_pkg = False
    if use_pkg:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            pc, pd_ = os.path.join(td, "r.cfg"), os.path.join(td, "r.dat")
            open(pc, "wb").write(cfg_blob); open(pd_, "wb").write(dat_blob)
            rec = _ct.Comtrade(); rec.load(pc, pd_)
            data = np.array([np.asarray(a, float) for a in rec.analog])
            t = np.asarray(rec.time, float)
            # cfg 의 샘플링 주파수가 정확하다 (시각 열은 µs 반올림). 0 이면 시각 열에서 구한다
            fs_in = parsed["rates"][0][0] if parsed["rates"][0][0] > 0 else float(1.0 / np.median(np.diff(t)))
            f0 = float(rec.frequency or parsed["lf"] or d.get("f0", 60))
            names = list(rec.analog_channel_ids)
            rec.close() if hasattr(rec, "close") else None
    else:
        data = read_dat(parsed, dat_blob)
        fs_in = parsed["rates"][0][0]
        if fs_in <= 0:
            raise ValueError("cfg 의 샘플링 주파수가 0 입니다 (최소 파서는 시각 기반 샘플링을 지원하지 않음)")
        f0 = float(parsed["lf"] or d.get("f0", 60))
        names = [c.name for c in parsed["analogs"]]
    phs = [c.ph for c in parsed["analogs"]]
    ulist = [c.unit for c in parsed["analogs"]]

    idx, volt = _map_phases(names, phs, ulist, ccfg.get("comtrade", {}))
    if len(idx) == 3:
        sel = [idx[p] for p in "abc"]; ch = {p: names[idx[p]] for p in "abc"}; is3 = True
    elif volt:
        sel = [volt[0]]; ch = {"v": names[volt[0]]}; is3 = False
    else:
        raise ValueError("전압 채널을 찾지 못했습니다 (channels.yaml 의 comtrade 절 확인)")
    scale = np.array([_unit_scale(ulist[i]) for i in sel])[:, None]
    raw = data[sel] * scale
    raw = raw if is3 else raw[0]
    fmt = "comtrade-" + parsed["ft"].lower()
    return _finish(raw, fs_in, f0, vnom, units, name, sha256_bytes(cfg_blob, dat_blob), fmt, ch,
                   parsed["start"], is3)


def write_comtrade(base: str, x_volt: np.ndarray, fs: float, f0: float = 60.0, ft: str = "ASCII",
                   names=("VA", "VB", "VC"), station: str = "EXAMPLE", start: dt.datetime | None = None):
    """예시·테스트용 COMTRADE(1999) 쓰기. base + .cfg / .dat"""
    x = np.atleast_2d(np.asarray(x_volt, float))
    n_a, n = x.shape
    names = list(names)[:n_a] if n_a > 1 else ["V"]
    phs = ["A", "B", "C"][:n_a] if n_a > 1 else [""]
    peak = np.maximum(np.abs(x).max(axis=1), 1e-9)
    a = peak / 32000.0 if ft == "BINARY" else np.ones(n_a)
    start = start or dt.datetime(2026, 1, 1, 0, 0, 0)
    ts = start.strftime("%d/%m/%Y,%H:%M:%S.%f")
    lines = [f"{station},PQSVC,1999", f"{n_a},{n_a}A,0D"]
    for i in range(n_a):
        lines.append(f"{i + 1},{names[i]},{phs[i]},,V,{a[i]:.10g},0,0,-32767,32767,1,1,P")
    lines += [f"{f0:g}", "1", f"{fs:g},{n}", ts, ts, ft, "1"]
    with open(base + ".cfg", "w", encoding="ascii", newline="\r\n") as f:
        f.write("\n".join(lines) + "\n")
    tus = np.round(np.arange(n) / fs * 1e6).astype(np.int64)
    if ft == "ASCII":
        with open(base + ".dat", "w", encoding="ascii", newline="\r\n") as f:
            for k in range(n):
                f.write(f"{k + 1},{tus[k]}," + ",".join(f"{v:.6f}" for v in x[:, k]) + "\n")
    elif ft == "BINARY":
        dtype = np.dtype([("n", "<u4"), ("t", "<u4"), ("a", "<i2", (n_a,))])
        rec = np.zeros(n, dtype=dtype)
        rec["n"] = np.arange(1, n + 1); rec["t"] = tus
        rec["a"] = np.round(x / a[:, None]).T.astype(np.int16)
        rec.tofile(base + ".dat")
    else:
        raise ValueError("ft 는 ASCII 또는 BINARY")


def read_any(files: dict[str, bytes], **kw) -> Waveform:
    """업로드 묶음 {파일 이름: bytes} → Waveform. .csv 하나 또는 .cfg + .dat 한 쌍."""
    low = {k.lower(): k for k in files}
    cfgs = [k for k in low if k.endswith(".cfg")]
    if cfgs:
        c = low[cfgs[0]]
        d = next((low[k] for k in low if k.endswith(".dat") and k[:-4] == cfgs[0][:-4]), None) \
            or next((low[k] for k in low if k.endswith(".dat")), None)
        if d is None:
            raise ValueError(".cfg 와 짝이 되는 .dat 파일이 없습니다")
        kw.pop("fs", None); kw.pop("f0", None)
        return read_comtrade(files[c], files[d], name=c, **kw)
    csvs = [low[k] for k in low if k.endswith(".csv")]
    if csvs:
        return read_csv(files[csvs[0]], name=csvs[0], **kw)
    raise ValueError("CSV 또는 COMTRADE(.cfg + .dat) 파일을 올려 주세요")
