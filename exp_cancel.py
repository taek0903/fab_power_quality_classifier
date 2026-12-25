"""
저주파 잡음 상쇄 시험 - 잡음과 반대인 파형을 더하면 오경보와 미검출이 얼마나 주는가

  [1] 이상적인 상쇄 : 잡음을 정확히 안다고 가정하고 특정 주파수 대역만 없앤다 (실제로는 불가능).
      규칙은 상쇄된 줄 모르고 여유 폭을 그대로 두므로, 여유 폭 0인 경우도 함께 본다
  [2] 파형 하나만 볼 때 : 한 주기 이동 평균을 저주파 잡음으로 보고 뺀다
  [3] 기준 센서가 따로 있을 때 : 잡음만 재는 두 번째 센서로 상쇄 파형을 만든다.
      센서 자체 오차, 상쇄 파형의 지연, 기준 센서에 전압이 섞이는 경우를 함께 본다
판정은 segment_rule(구간 맞춤, k=5) 그대로다. 난수 6001~6003 (처음 사용), 유형당 400개.
  python exp_cancel.py
"""
import sys, os; sys.path.insert(0, '.')
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import pq_signal as P, segment_rule as SR, exp_shape_switch as E
FQ = np.fft.rfftfreq(P.N, 1/P.FS); KA = np.ones(64)/64


def band(x, lo, hi): F = np.fft.rfft(x); F[(FQ < lo) | (FQ > hi)] = 0; return np.fft.irfft(F, P.N)
def delay(x, ms): return np.fft.irfft(np.fft.rfft(x)*np.exp(-2j*np.pi*FQ*ms/1000), P.N)
def movavg(x): return np.convolve(np.pad(x, (32, 31), mode='edge'), KA, 'valid')


def ref_cancel(s, n, rng, err_db, ms=0., leak=0.):
    """기준 센서 = 잡음 + 센서 자체 오차 + 새어 든 전압. 측정 파형에 가장 잘 맞는 배율로 빼 준다."""
    r = n + E.noise('white', n.std()*10**(-err_db/20), rng) + leak*s
    x = s+n
    u = 2*np.pi*60*P.t; B = np.c_[np.sin(u), np.cos(u)]                # 배율은 60Hz를 뺀 나머지로 구한다
    q = lambda v: v - B@np.linalg.lstsq(B, v, rcond=None)[0]
    g = (q(x)@q(r))/(q(r)@q(r)); return x - g*delay(r, ms)


CASES = [('상쇄 없음', lambda s, n, r: s+n),
         ('[1] 0~30Hz 제거', lambda s, n, r: s+n-band(n, 0, 30)),
         ('[1] 30~90Hz 제거', lambda s, n, r: s+n-band(n, 30, 90)),
         ('[1] 0~90Hz 제거', lambda s, n, r: s+n-band(n, 0, 90)),
         ('상쇄 없음, 여유 폭 0', lambda s, n, r: s+n),
         ('[1] 0~30Hz 제거, 여유 폭 0', lambda s, n, r: s+n-band(n, 0, 30)),
         ('[1] 0~90Hz 제거, 여유 폭 0', lambda s, n, r: s+n-band(n, 0, 90)),
         ('[1] 90Hz 위 제거', lambda s, n, r: s+n-band(n, 90.1, 1e9)),
         ('[2] 이동 평균 빼기', lambda s, n, r: s+n-movavg(s+n)),
         ('[3] 센서 오차 20dB', lambda s, n, r: ref_cancel(s, n, r, 20)),
         ('[3] 센서 오차 10dB', lambda s, n, r: ref_cancel(s, n, r, 10)),
         ('[3] 20dB, 지연 1ms', lambda s, n, r: ref_cancel(s, n, r, 20, 1.)),
         ('[3] 20dB, 지연 3ms', lambda s, n, r: ref_cancel(s, n, r, 20, 3.)),
         ('[3] 20dB, 지연 8ms', lambda s, n, r: ref_cancel(s, n, r, 20, 8.)),
         ('[3] 20dB, 전압 10% 섞임', lambda s, n, r: ref_cancel(s, n, r, 20, 0., .1))]


def job(a):
    snr, seed = a; rng = np.random.default_rng(seed); r2 = np.random.default_rng(seed+50); y = []; p = {k: [] for k, _ in CASES}
    for lab in range(6):
        for _ in range(400):
            s = E.flicker(rng) if lab == 5 else E.clean(lab, rng, phase=True)
            n = E.noise('pink', np.sqrt((s**2).mean()/10**(snr/10)), rng); y.append(lab)
            for k, f in CASES: p[k].append(SR.classify(SR.extract(f(s, n, r2)), 0. if '여유 폭 0' in k else None))
    y = np.array(y); return {k: E.score(np.array(v), y) for k, v in p.items()}


if __name__ == '__main__':
    with ProcessPoolExecutor(os.cpu_count()) as ex: J = list(ex.map(job, [(s, d) for s in (15, 12) for d in (6001, 6002, 6003)]))
    out = []
    for i, snr in enumerate((15, 12)):
        print(f'\n저주파 잡음 {snr}dB   정확도 5종 | 오경보/400 | 미검출/1600 | 출렁임을 정상으로/400')
        for k, _ in CASES:
            R = [j[k] for j in J[3*i:3*i+3]]; g = lambda q: (min(r[q] for r in R), max(r[q] for r in R)); a, f, m, l = map(g, ('acc', 'fa', 'miss', 'flk'))
            print(f'  {k:22s} {a[0]:.3f}~{a[1]:.3f} | {f[0]}~{f[1]} | {m[0]}~{m[1]} | {l[0]}~{l[1]}')
            out.append(dict(SNR=snr, 방법=k, 정확도_최소=a[0], 정확도_최대=a[1], 오경보_최소=f[0], 오경보_최대=f[1], 미검출_최소=m[0], 미검출_최대=m[1], 출렁임정상_최소=l[0], 출렁임정상_최대=l[1]))
    pd.DataFrame(out).round(4).to_csv('results/noise_cancel.csv', index=False, encoding='utf-8-sig')
