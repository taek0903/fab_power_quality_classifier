"""
서지 구분 시험
  서지 파형 : 정상 전압에 한쪽으로 솟았다가 지수로 줄어드는 펄스를 더한다. 꼭대기 0.5~6pu, 시정수 0.1~1.5ms,
              방향과 위치 무작위. 16배 촘촘히 만든 뒤 표본 간격으로 평균한다. 범위는 임의로 정했다.
  기준      : 난수 777로만 정한다. 서지가 아닌 파형을 서지로 보는 비율이 모든 조건에서 0.5% 이하인 값 중 검출률 최고
  시험      : 처음 쓰는 난수 7001~7003
  python exp_surge.py           합성 파형 (CPU 2개로 5~8분)
  python exp_surge.py zenodo    Zenodo 계측 파형 (기준은 surge_rule 값)
결과: results/surge.csv, surge_size.csv
"""
import sys, os, itertools; sys.path.insert(0, '.')
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import pq_signal as P, adaptive_rule as AR, segment_rule as SR, surge_rule as G, exp_shape_switch as E, exp_wide_noise as W


def pulse(rng):
    M = 16; t = np.arange(P.N*M)/P.FS/M; d = t - rng.uniform(.5, 9.5)/60; tau = rng.uniform(.1, 1.5)/1e3; pk = rng.uniform(.5, 6)
    return (np.where(d >= 0, np.exp(-np.maximum(d, 0)/tau), 0)*pk*rng.choice([-1, 1])).reshape(P.N, M).mean(1), pk, tau*1e3


def surges(kind, snr, seed, n, base=0):
    """base=0 정상 + 서지, base=1 강하 + 서지. 잡음 크기는 서지를 뺀 전압 기준"""
    rng = np.random.default_rng(seed+50000+base); X, I = [], []
    for _ in range(n):
        s = E.clean(base, rng, phase=True); p, pk, tau = pulse(rng)
        X.append(s + p + W.noise(kind, np.sqrt((s**2).mean()/10**(snr/10)), rng)); I.append((pk, tau, np.abs(p).max()))
    return X, np.array(I)


def job_tune(a):
    k, s, seed, n = a; X, y = W.make(k, s, seed, n); Z, _ = surges(k, s, seed, n); f = lambda x: G.clusters(G.deviation(x))
    return [f(x) for x in X], y, [f(x) for x in Z]


def old(x): return AR.classify(E.extract_v2(x) if E.band_db(x) > E.SW else AR.extract_adaptive(x))[0]


def job_test(a):
    k, s, seed, n = a; X, y = W.make(k, s, seed, n); Z, I = surges(k, s, seed, n); B, _ = surges(k, s, seed, n, 1)
    j = [G.judge(x) for x in X]; z = [G.judge(x) for x in Z]; b = [G.judge(x) for x in B]
    flag, lab, seg = np.array([bool(q[0]) for q in j]), np.array([q[1] for q in j]), np.array([SR.classify(SR.extract(x)) for x in X])
    new = np.where(flag & (lab == 0), 6, lab)                      # 서지로만 판정하면 라벨 6
    return dict(false=int(flag.sum()), n=len(y), acc0=E.score(seg, y), acc1=E.score(new, y),
                hit=np.array([bool(q[0]) for q in z]), rest=np.array([q[1] for q in z]), I=I,
                old0=int(sum(old(x) == 0 for x in Z)), seg0=int(sum(SR.classify(SR.extract(x)) == 0 for x in Z)),
                both=int(sum(bool(q[0]) and q[1] == 1 for q in b)), bhit=int(sum(bool(q[0]) for q in b)))


def run():
    ex = ProcessPoolExecutor(os.cpu_count()); base = ('white', 'pink', 'impulse')
    D = list(ex.map(job_tune, [(k, s, 777, 200) for k in base for s in (30, 20, 15, 12)])); L = []
    for v in itertools.product((.4, .5, .6), (8, 10, 12, 15), (2, 3, 4), (1, 2, 3, 4)):
        fa = max(np.mean([bool(G.pick(c, *v)) for c in C]) for C, _, _ in D); hit = np.mean([np.mean([bool(G.pick(c, *v)) for c in Z]) for _, _, Z in D])
        L.append((fa, hit, v))
    b = max((q for q in L if q[0] <= .005), key=lambda q: q[1])
    print('[1] 기준 정하기 (난수 777): PEAK, RATIO, W_MIN, N_MAX =', b[2], '| 서지가 아닌데 서지로 본 비율 최대 %.2f%%, 검출률 %.1f%%' % (b[0]*100, b[1]*100))
    assert tuple(b[2]) == (G.PEAK, G.RATIO, G.W_MIN, G.N_MAX), 'surge_rule.py의 기준과 다르다'
    cond = [(k, s) for k in base for s in (30, 20, 15, 12)] + [(k, s) for k in ('brown', 'mixed') for s in (20, 15)]
    J = list(ex.map(job_test, [(k, s, sd, 200) for k, s in cond for sd in (7001, 7002, 7003)])); out = []; A = []
    print('[2] 시험 (난수 7001~7003, 조건마다 서지 600건, 서지 아닌 파형 3,600건)')
    print('  조건 | 서지 검출률 | 서지를 정상으로: 전환식, 구간 맞춤, 이번 | 서지 아닌데 서지로 | 강하+서지를 둘 다 맞힘 | 5종 정확도 전 -> 후')
    for i, (k, s) in enumerate(cond):
        R = J[3*i:3*i+3]; h = np.concatenate([r['hit'] for r in R]); q = np.concatenate([r['rest'] for r in R]); n = len(h); A.append((np.concatenate([r['I'] for r in R]), h))
        S = lambda f: sum(r[f] for r in R); a0, a1 = [np.mean([r[c]['acc'] for r in R]) for c in ('acc0', 'acc1')]
        d = dict(잡음=W.KIND[k], SNR=s, 서지검출률=h.mean(), 서지를정상으로_전환식=S('old0')/n, 서지를정상으로_구간맞춤=S('seg0')/n, 서지를정상으로_이번=(~h & (q == 0)).mean(),
                 서지로오판_건수=S('false'), 서지로오판_전체=S('n'), 강하와서지_둘다=S('both')/n, 강하와서지_서지검출=S('bhit')/n, 정확도_전=a0, 정확도_후=a1, 서지만으로판정=(h & (q == 0)).mean())
        out.append(d); print(f"  {W.KIND[k]} {s}dB | {d['서지검출률']:.1%} | {d['서지를정상으로_전환식']:.1%} {d['서지를정상으로_구간맞춤']:.1%} {d['서지를정상으로_이번']:.1%} | {d['서지로오판_건수']}/{d['서지로오판_전체']} | {d['강하와서지_둘다']:.1%} | {a0:.3f} -> {a1:.3f}")
    I = np.concatenate([a for a, _ in A]); h = np.concatenate([b for _, b in A]); rows = []
    print('[3] 서지 크기와 길이별 검출률 (모든 조건 합침)')
    for lo, hi in ((.5, 1), (1, 2), (2, 4), (4, 6)):
        for a, b in ((.1, .3), (.3, .7), (.7, 1.5)):
            m = (I[:, 0] >= lo) & (I[:, 0] < hi) & (I[:, 1] >= a) & (I[:, 1] < b); rows.append(dict(꼭대기=f'{lo}~{hi}pu', 시정수=f'{a}~{b}ms', 건수=int(m.sum()), 검출률=h[m].mean(), 기록된꼭대기_중앙값=np.median(I[m, 2])))
            print(f'  꼭대기 {lo}~{hi}pu, 시정수 {a}~{b}ms : {h[m].mean():.1%} ({m.sum()}건, 표본에 남은 꼭대기 중앙값 {np.median(I[m, 2]):.2f}pu)')
    pd.DataFrame(out).round(4).to_csv('results/surge.csv', index=False, encoding='utf-8-sig'); pd.DataFrame(rows).round(4).to_csv('results/surge_size.csv', index=False, encoding='utf-8-sig')


def zenodo():
    from scipy.signal import resample_poly
    d = pd.read_csv('data/PDQ_10c_Clasiffy_data.csv').to_numpy(np.float64); X = resample_poly(d[:, :-1], 5, 8, axis=1); n = d[:, -1].astype(int)
    print('Zenodo (번호 뜻은 추정, 500개씩)')
    for c in range(10):
        r = [G.judge(x) for x in X[n == c]]; f = np.array([bool(q[0]) for q in r]); l = np.array([q[1] for q in r])
        print(f'  번호 {c}: 서지로 판정 {f.sum()} | 나머지 판정(정상 강하 상승 정전 고조파 출렁임) {np.bincount(l, minlength=6)} | 서지도 이상도 아님 {(~f & (l == 0)).sum()}')


if __name__ == '__main__':
    zenodo() if 'zenodo' in sys.argv else run()
