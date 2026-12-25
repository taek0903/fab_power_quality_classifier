"""
최저 전압 보정 시험
  파형  : exp_recovery.py의 다섯 모양 (범위는 임의로 정한 값)
  기준  : 난수 9777로만 정한다. 모든 조건의 절대 오차 평균이 가장 작은 GAIN
  시험  : 처음 쓰는 난수 9001~9003, 조건마다 600건
  0.5pu 판단 : 실제 최저 전압이 0.5pu 아래인지 맞히는지 본다. SEMI F47이 200ms까지 견디라고 하는 깊이가 50%다
  python exp_depth.py           합성 파형
  python exp_depth.py zenodo    Zenodo 강하, 정전 (잡음이 거의 없어 실효값 최소를 정답으로 본다)
결과: results/depth.csv
"""
import sys, os; sys.path.insert(0, '.')
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import adaptive_rule as AR, depth_rule as D, exp_shape_switch as E, exp_wide_noise as W, exp_recovery as X
GS = [10, 20, 30, 40, 60, 80, 120, 200, 1e9]
M = ['실효값 최소', '구간 맞춤', '이번 보정']


def rmsmin(x): return (E.extract_v2(x) if E.band_db(x) > E.SW else AR.extract_adaptive(x))['rms_min_c']


def job(a):
    k, kind, snr, seed, n = a; rng = np.random.default_rng(seed*10+k); out = []
    for _ in range(n):
        s, low, _ = X.shape(k, rng); x = s+W.noise(kind, np.sqrt((s**2).mean()/10**(snr/10)), rng); out.append((low, rmsmin(x), D.fits(x)))
    return out


def run():
    ex = ProcessPoolExecutor(os.cpu_count()); C = [(k, n, s) for n, s in (('white', 20), ('pink', 20), ('pink', 15), ('impulse', 20)) for k in range(5)]
    T = list(ex.map(job, [(*c, 9777, 100) for c in C])); e = {g: np.mean([np.mean([abs(D.pick(f, g)-l) for l, _, f in J]) for J in T]) for g in GS}
    print('[1] 기준 정하기 (난수 9777) 절대 오차 평균:', {('안 씀' if g > 1e8 else g): round(float(v), 4) for g, v in e.items()}); best = min(e, key=e.get)
    print('    고른 GAIN =', best); assert best == D.GAIN, 'depth_rule.py의 GAIN과 다르다'
    J = list(ex.map(job, [(*c, sd, 200) for c in C for sd in (9001, 9002, 9003)])); out = []; last = None
    print('[2] 시험 (난수 9001~9003, 조건마다 600건). 오차 중앙값 / 절대 오차 중앙값 / 90%가 이 안에 듦 (pu) | 0.5pu 아래인지 맞힌 비율')
    for i, (k, n, s) in enumerate(C):
        R = [r for q in J[3*i:3*i+3] for r in q]; L = np.array([r[0] for r in R]); V = {M[0]: np.array([r[1] for r in R]), M[1]: np.array([r[2]['one'] for r in R]), M[2]: np.array([D.pick(r[2]) for r in R])}
        if (n, s) != last: print(f'\n  {W.KIND[n]} {s}dB'); last = (n, s)
        near = np.abs(L-.5) < .1; txt = []
        for m in M:
            d = V[m]-L; ok = (V[m] < .5) == (L < .5); a = np.abs(d); txt.append(f'{m} {np.median(d):+.3f}/{np.median(a):.3f}/{np.percentile(a, 90):.3f} | {ok.mean():.1%}')
            out.append(dict(잡음=W.KIND[n], SNR=s, 모양=X.SHAPES[k], 방식=m, 오차중앙값=np.median(d), 절대오차중앙값=np.median(a), 절대오차90=np.percentile(a, 90), 절대오차평균=a.mean(), 판단_05pu=ok.mean(), 판단_05pu_근처=ok[near].mean() if near.any() else np.nan, 근처건수=int(near.sum())))
        print(f'    {X.SHAPES[k]:8s} ' + '   '.join(txt))
    d = pd.DataFrame(out).round(4); d.to_csv('results/depth.csv', index=False, encoding='utf-8-sig')
    print('\n[3] 모든 조건 평균'); print(d.groupby('방식', sort=False)[['절대오차중앙값', '절대오차90', '절대오차평균', '판단_05pu', '판단_05pu_근처']].mean().round(4).to_string())


def zenodo():
    from scipy.signal import resample_poly
    d = pd.read_csv('data/PDQ_10c_Clasiffy_data.csv').to_numpy(np.float64)
    for c, nm in ((2, '강하'), (5, '정전')):
        Z = resample_poly(d[d[:, -1] == c][:, :-1], 5, 8, axis=1); L = np.array([AR.moving_rms(x, 32).min() for x in Z]); f = [D.fits(x) for x in Z]
        for m, v in ((M[1], np.array([q['one'] for q in f])), (M[2], np.array([D.pick(q) for q in f]))): a = np.abs(v-L); print(f'  {c}번({nm}, 번호 뜻은 추정) {m}: 오차 중앙값 {np.median(v-L):+.4f}, 절대 오차 90% {np.percentile(a, 90):.4f}pu')


if __name__ == '__main__': zenodo() if 'zenodo' in sys.argv else run()
