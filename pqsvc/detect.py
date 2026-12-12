"""이벤트 구간 검출 — 긴 기록에서 이벤트가 난 구간을 잘라 낸다.

방법 (연구 코드의 잡음 보정을 그대로 쓴다)
  1. 상마다 잡음 바닥 σ 추정 (adaptive_rule.noise_floor)
  2. 반주기 이동 실효값 → 잡음 편향 보정 √(rms² − 2σ²)
  3. 보호대 g = z · (반주기 실효값의 잡음 흔들림 표준편차) 를 임계값 안쪽에 둔다
     흔들림 표준편차는 √((2σ² + 2σ⁴)/32) 를 쓴다. adaptive_rule.rms_noise_sd 의 근사 √((σ² + σ⁴)/32) 보다
     √2 배 큰데, 정현파 × 잡음 교차항의 분산이 2σ² 이기 때문이다 (합성 기록에서 실측 흔들림과 맞음).
     연구 근사를 그대로 쓰면 수 초 길이 기록에서 15 dB 기준 기록당 10건 넘게 오검출된다.
     분류 단계(adaptive_rule.classify)는 연구 코드 그대로 둔다 — 재현성 유지.
  4. 어느 상이든 실효값 < sag − g 또는 > swell + g 인 구간 = 실효값 이벤트
     지속시간 = 실효값이 기준을 벗어나 있던 시간 (반주기 실효값이 기준을 넘나든 시각 차)
  5. 실효값 이벤트가 없는 곳에서 주기별 THD(잡음 보정, 10주기 이동 중앙값) > 기준 인 구간 = 고조파 구간
     기준에도 잡음 보호대를 둔다 (thd_cutoff). 보호대가 없으면 15 dB 에서 정상 기록이 고조파로 잇달아 검출된다.

임계값(sag/swell/interruption/thd_limit/min_duration_cycles/guard_z)은 호출하는 쪽이 기준 프로파일에서 넘긴다.
여기서 정하는 '종류'는 잠정값이고, 최종 분류는 classify 단계에서 한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import adaptive_rule as AR

SPC = 64
HALF = SPC // 2
MERGE_GAP = SPC            # 1주기보다 짧게 끊긴 구간은 하나로 합친다
HARM_MIN_CYCLES = 3        # 고조파 구간 최소 길이 [주기]
HARM_MEDIAN = 10           # 주기별 THD 이동 중앙값 길이 [주기] — 연구 코드의 단상 판정 창과 같다


@dataclass
class Segment:
    start: int                     # 표준화 파형의 샘플 위치 (포함)
    end: int                       # (제외)
    kind: str                      # 잠정 종류: sag / swell / interruption / harmonic
    phase: str                     # 가장 크게 벗어난 상 (a/b/c, 단상은 v)
    retained_pu: float             # 구간 내 최저 실효값 (세 상 중 최저, 잡음 보정)
    max_pu: float                  # 구간 내 최고 실효값
    thd: float = 0.0               # 구간 THD (잡음 보정, 중앙값)
    guard_pu: float = 0.0          # 검출에 쓴 보호대 — 실효값 이벤트: 실제 sag 기준 = sag_pu − guard_pu
                                   #                     고조파: 실제 THD 기준 = thd_limit + guard_pu
    phase_min: dict = field(default_factory=dict)

    def duration_s(self, fs: float) -> float:
        return (self.end - self.start) / fs


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """True 연속 구간 [(시작, 끝)) 목록"""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _merge(runs, gap):
    out = []
    for s, e in runs:
        if out and s - out[-1][1] < gap:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def noise_info(x2: np.ndarray, z: float):
    """상별 σ, 칸당 잡음 전력, 보호대 g"""
    nf = [AR.noise_floor(r) for r in x2]
    sigma = np.array([s for s, _ in nf]); pbin = np.array([p for _, p in nf])
    g = z * np.sqrt(2) * AR.rms_noise_sd(float(np.mean(sigma)), HALF)
    return sigma, pbin, g


def corrected_rms(x2: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """(상, n − 32) 반주기 이동 실효값 [정격 대비], 잡음 편향 보정"""
    rms = np.array([AR.moving_rms(r, HALF) for r in x2])
    return np.sqrt(np.maximum(rms ** 2 - 2 * sigma[:, None] ** 2, 0))


def cycle_excess(x2: np.ndarray, pbin: np.ndarray) -> np.ndarray:
    """(상, 주기) 주기별 고조파 초과 전력비 (Σ_{2..15} Y_k² − 14p) / Y_1². √ 하면 잡음 보정 THD.
    기본파가 거의 없는 주기(< 0.05)는 0."""
    out = []
    for r, p in zip(x2, pbin):
        Y = AR.cycle_spectra(r); f = Y[:, 1]
        h = np.sum(Y[:, 2:16] ** 2, axis=1)
        out.append(np.where(f > 0.05, (h - AR.N_THD_BINS * p) / np.maximum(f, 1e-9) ** 2, 0.0))
    return np.array(out)


def thd_cutoff(thd_limit: float, pbin: float, z: float, k: int = HARM_MEDIAN) -> float:
    """고조파 검출 기준 (전력비). 잡음 칸 14개 합의 주기별 흔들림 sd = √14·p (칸 전력은 지수분포),
    k 주기 중앙값이면 약 1.25·√14·p/√k. 보호대 z 를 더한다. √ 하면 실제 THD 검출 기준."""
    return thd_limit ** 2 + z * 1.25 * np.sqrt(AR.N_THD_BINS) * pbin / np.sqrt(k)


def _rolling_median(v: np.ndarray, k: int = HARM_MEDIAN) -> np.ndarray:
    if len(v) < k:
        return np.full_like(v, np.median(v)) if len(v) else v
    vp = np.pad(v, (k // 2, k - 1 - k // 2), mode="edge")      # 짝수 k 도 길이 유지
    return np.median(np.lib.stride_tricks.sliding_window_view(vp, k), axis=1)


def detect(x: np.ndarray, th: dict) -> list[Segment]:
    """표준화 파형(단상 (n,) / 3상 (3, n)) → 이벤트 구간 목록 (시간순).

    th: sag_pu, swell_pu, interruption_pu, thd_limit, min_duration_cycles, guard_z
    """
    x2 = np.atleast_2d(x)
    phases = "abc" if x2.shape[0] == 3 else "v" * x2.shape[0]
    sigma, pbin, g = noise_info(x2, th.get("guard_z", 3.0))
    rms = corrected_rms(x2, sigma)
    lo, hi = rms.min(axis=0), rms.max(axis=0)
    off = (lo < th["sag_pu"] - g) | (hi > th["swell_pu"] + g)

    # 실효값 rms[i] 는 샘플 i ~ i+32 창 → 창 중앙(i + 16)의 값으로 본다
    min_len = max(int(round(th["min_duration_cycles"] * SPC * 0.5)), 4)
    segs = []
    for s, e in _merge(_runs(off), MERGE_GAP):
        if e - s < min_len:
            continue
        r = rms[:, s:e]
        pmin = r.min(axis=1); pmax = r.max(axis=1)
        rmin, rmax = float(pmin.min()), float(pmax.max())
        if rmin < th["interruption_pu"]:
            kind, ph = "interruption", int(np.argmin(pmin))
        elif rmin < th["sag_pu"] - g:
            kind, ph = "sag", int(np.argmin(pmin))
        else:
            kind, ph = "swell", int(np.argmax(pmax))
        segs.append(Segment(start=int(s + HALF // 2), end=int(min(e + HALF // 2, x2.shape[1])), kind=kind,
                            phase=phases[ph], retained_pu=rmin, max_pu=rmax,
                            guard_pu=float(g),
                            phase_min={phases[i]: float(pmin[i]) for i in range(len(pmin))}))

    # 고조파 — 실효값 이벤트(앞뒤 1주기 포함)가 없는 주기만 본다
    ex = cycle_excess(x2, pbin)                                   # (상, 주기)
    n_cyc = ex.shape[1]
    busy = np.zeros(n_cyc, bool)
    for sg in segs:
        busy[max(sg.start // SPC - 1, 0): min(sg.end // SPC + 2, n_cyc)] = True
    med = np.array([_rolling_median(np.where(busy, 0.0, e)) for e in ex])
    cut = thd_cutoff(th["thd_limit"], float(pbin.max()), th.get("guard_z", 3.0))
    worst = med.max(axis=0)
    for cs, ce in _runs((worst > cut) & ~busy):
        if ce - cs < HARM_MIN_CYCLES:
            continue
        s, e = cs * SPC, ce * SPC
        ph_thd = np.sqrt(np.maximum(np.median(ex[:, cs:ce], axis=1), 0))
        r = rms[:, s:min(e, rms.shape[1])]
        segs.append(Segment(start=int(s), end=int(e), kind="harmonic", phase=phases[int(np.argmax(ph_thd))],
                            retained_pu=float(r.min()), max_pu=float(r.max()), thd=float(ph_thd.max()),
                            guard_pu=float(np.sqrt(cut) - th["thd_limit"]),
                            phase_min={phases[i]: float(r[i].min()) for i in range(r.shape[0])}))
    return sorted(segs, key=lambda sg: sg.start)


def window(seg: Segment, n_total: int, cycles: int, lead_cycles: float | None = None) -> tuple[int, int]:
    """분류기에 넣을 창 [s, e). 연구 코드 학습 데이터처럼 이벤트가 창 안에 들어오게 자른다.
      lead_cycles 를 주면 이벤트 시작 lead_cycles 주기 전부터 (3상: 학습 데이터가 1~4주기에서 시작, 회복 꼬리 확보)
      아니면 이벤트를 창 가운데에 두고, 창보다 길면 시작 1주기 전부터. 기록이 짧으면 기록 전체."""
    w = cycles * SPC
    if n_total <= w:
        return 0, n_total
    if seg.kind == "harmonic":
        s = seg.start
    elif lead_cycles is not None:
        s = seg.start - int(lead_cycles * SPC)
    elif seg.end - seg.start <= w - SPC:
        s = (seg.start + seg.end) // 2 - w // 2
    else:
        s = seg.start - SPC
    s = int(np.clip(s, 0, n_total - w))
    return s, s + w
