"""
저주파 전환식 보완 — 실효값 곡선의 '모양' + 저·고주파 dB 차이

문제: 전환식(dB 차이 > 10 이면 저주파 잡음 보정)은 플리커처럼 '신호' 자체가 저주파로 출렁여도
      잡음으로 보고 빼 버린다 (Zenodo 플리커 500개 중 481개를 정상으로 판정).
생각: 플리커의 실효값 곡선은 규칙적인 모양(정현파·삼각파·구형파)으로 출렁이고, 잡음은 불규칙하다.
방법: 실효값 곡선을 세 가지 틀(주기·위상을 바꿔 가며)에 맞춰 가장 잘 맞는 R² 를 구한다.
      dB 차이 > 10 이고 R² 가 기준 미만일 때만 저주파 잡음 보정으로 바꾼다.
기준: R² 기준값은 난수 777 로 정하고, 시험은 난수 1001~1003 으로 한다.

  python exp_shape_switch.py           합성 파형 시험
  python exp_shape_switch.py zenodo    Zenodo 계측 파형 (data/PDQ_10c_Clasiffy_data.csv)
"""
import sys; sys.path.insert(0, '.')
import numpy as np
from scipy import signal as sg
import pq_signal as P, adaptive_rule as AR

src = open('exp_lowfreq_noise.py', encoding='utf-8').read().split("mode=sys.argv")[0]
G = {}; exec(src, G)
band_db, extract_v2, clean, noise, C, SW = G['band_db'], G['extract_v2'], G['clean'], G['noise'], G['C'], G['SW']
N, t = P.N, P.t
SPC = 64

# ── 실효값 곡선: 한 주기 창을 한 칸씩 밀며 구한 실효값 × √2 (577점) ──
def envelope(s):
    c = np.concatenate([[0.], np.cumsum(s * s)])
    return np.sqrt((c[SPC:] - c[:-SPC]) / SPC * 2)

L = N - SPC + 1
_u = np.arange(L) / L                     # 창 전체 = 0~1
FGRID = np.arange(0.5, 4.51, 0.25)        # 창 안에 들어가는 출렁임 횟수
PHASES = np.linspace(0, 1, 16, endpoint=False)
SHAPES = {'정현파': lambda x: np.sin(2*np.pi*x),
          '삼각파': lambda x: sg.sawtooth(2*np.pi*x, 0.5),
          '구형파': lambda x: np.sign(np.sin(2*np.pi*x))}
_B, _NAME = [], []
for nm, fn in SHAPES.items():
    for f in FGRID:
        for ph in PHASES:
            b = fn(f * _u + ph); b = b - b.mean(); n = np.linalg.norm(b)
            if n > 1e-9: _B.append(b / n); _NAME.append(nm)
_B = np.array(_B)

def shape_fit(s):
    """실효값 곡선이 세 틀 중 하나에 맞는 정도. (R², 가장 잘 맞는 틀)"""
    d = envelope(s); d = d - d.mean(); e = (d * d).sum()
    if e < 1e-12: return 0.0, '-'
    r2 = (_B @ d) ** 2 / e; k = int(np.argmax(r2))
    return float(r2[k]), _NAME[k]

TH_R2 = None                               # 777 로 정한 뒤 아래에서 채운다

def judge_db(s):                           # 기존 전환식 (dB 만)
    return AR.classify(extract_v2(s) if band_db(s) > SW else AR.extract_adaptive(s))[0]

def judge_shape(s):                        # dB + 모양
    lowfreq = band_db(s) > SW and shape_fit(s)[0] < TH_R2
    return AR.classify(extract_v2(s) if lowfreq else AR.extract_adaptive(s))[0]

def flicker(rng, phase=True):
    """플리커: 진폭이 5~25 Hz 로 출렁임, 깊이 10~20% (정상 대비)"""
    ph = rng.uniform(0, 2*np.pi) if phase else 0
    fm, m, pm = rng.uniform(5, 25), rng.uniform(0.10, 0.20), rng.uniform(0, 2*np.pi)
    return (1 + m * np.sin(2*np.pi*fm*t + pm)) * np.sin(P.w*t + ph)

def make(kind, snr, seed, n=400):
    """정상·강하·상승·정전·고조파 각 n 개 + 플리커 n 개(라벨 5). 시작 위상 무작위."""
    rng = np.random.default_rng(seed); X, y = [], []
    for lab in range(6):
        for _ in range(n):
            s = flicker(rng) if lab == 5 else clean(lab, rng, phase=True)
            X.append(s + noise(kind, np.sqrt((s**2).mean() / 10**(snr/10)), rng)); y.append(lab)
    return np.array(X), np.array(y)

def score(p, y):
    five = y < 5
    return dict(acc=(p[five] == y[five]).mean(),              # 5종 정확도
                fa=int((p[y == 0] != 0).sum()),                # 정상 400 중 오경보
                miss=int((p[(y > 0) & five] == 0).sum()),      # 이벤트 1600 중 정상 판정
                flk=int((p[y == 5] == 0).sum()))               # 플리커 400 중 정상 판정 (미검출)

def methods():
    return {'고정': lambda s: AR.classify(AR.extract_adaptive(s), 'fixed')[0],
            '보정': lambda s: AR.classify(AR.extract_adaptive(s))[0],
            '전환식(dB)': judge_db, '전환식(dB+모양)': judge_shape}

def calibrate():
    """난수 777, 20dB: 저주파 잡음이 섞인 정상 파형과 플리커 파형의 R² 분포로 기준을 정한다."""
    global TH_R2
    out = {}
    for kind in ('pink', 'white'):
        X, y = make(kind, 20, 777)
        out[kind] = (np.array([shape_fit(s)[0] for s in X]), y)
    r_pn = out['pink'][0][out['pink'][1] == 0]; r_pf = out['pink'][0][out['pink'][1] == 5]
    r_wf = out['white'][0][out['white'][1] == 5]
    print('R² 분포 (난수 777, 20dB)')
    for nm, r in (('저주파 잡음 + 정상', r_pn), ('저주파 잡음 + 플리커', r_pf), ('고른 잡음 + 플리커', r_wf)):
        print(f'  {nm:14s} 5/50/95% = {np.percentile(r,5):.3f} / {np.median(r):.3f} / {np.percentile(r,95):.3f}')
    # 정상(잡음) 99% 분위와 플리커 1% 분위의 가운데
    lo, hi = np.percentile(r_pn, 99), np.percentile(np.r_[r_pf, r_wf], 1)
    TH_R2 = float((lo + hi) / 2)
    print(f'  잡음 99% {lo:.3f}, 플리커 1% {hi:.3f} → 기준 R² = {TH_R2:.3f}' + ('' if hi > lo else '  ※ 분포가 겹침'))
    return TH_R2

def run_syn():
    for kind, nm in (('white', '고른 잡음'), ('pink', '저주파에 몰린 잡음'), ('impulse', '순간적으로 튀는 잡음')):
        R = {k: [] for k in methods()}
        for sd in (1001, 1002, 1003):
            X, y = make(kind, 20, sd)
            for k, f in methods().items():
                R[k].append(score(np.array([f(s) for s in X]), y))
        print(f'\n{nm} 20dB (난수 1001~1003)')
        for k, rs in R.items():
            g = lambda key: (min(r[key] for r in rs), max(r[key] for r in rs))
            a, fa, mi, fl = g('acc'), g('fa'), g('miss'), g('flk')
            print(f'  {k:12s} 5종 정확도 {a[0]:.3f}~{a[1]:.3f} | 오경보/400 {fa[0]}~{fa[1]} | 이벤트→정상/1600 {mi[0]}~{mi[1]} | 플리커→정상/400 {fl[0]}~{fl[1]}')

def run_zenodo():
    import pandas as pd
    from scipy.signal import resample_poly
    d = pd.read_csv('data/PDQ_10c_Clasiffy_data.csv').to_numpy(np.float64)
    X = resample_poly(d[:, :-1], 5, 8, axis=1); y = d[:, -1].astype(int)
    MAP = {0: 0, 1: 2, 2: 1, 3: 4, 5: 3}        # 추정 (exp_zenodo.py 와 같음)
    inn = np.isin(y, list(MAP)); yt = np.array([MAP.get(c, -1) for c in y])
    r2 = np.array([shape_fit(s)[0] for s in X])
    print('\nZenodo 번호별 R² 중앙값: ' + ' '.join(f'{c}:{np.median(r2[y==c]):.2f}' for c in range(10)))
    for k, f in methods().items():
        p = np.array([f(s) for s in X])
        print(f'  {k:12s} 5종 정확도 {(p[inn]==yt[inn]).mean():.3f} | 플리커(4)→정상 {int((p[y==4]==0).sum())}/500'
              f' | 8번→정상 {int((p[y==8]==0).sum())}/500 | 9번→정상 {int((p[y==9]==0).sum())}/500')

if __name__ == '__main__':
    calibrate()
    if len(sys.argv) > 1 and sys.argv[1] == 'zenodo':
        run_zenodo()
    else:
        run_syn()
