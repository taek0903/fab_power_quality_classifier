"""
넓은 잡음 범위 시험 - 여유 폭 연동, 구간 맞춤, 학습 모델 비교

  전환식(z=3), 전환식(z=0.75) : 지금까지의 방식
  여유 폭 연동  : 전환식에서 여유 폭만 max(0, k x 흔들림 - 0.08)로 바꾼 것
  구간 맞춤     : segment_rule.py
  RF 7특징      : 기존 특징 7개, 잡음 3종 x 40~15dB로 학습
  RF 구간특징   : segment_rule이 뽑은 값으로 같은 데이터를 학습

k는 난수 777로만 정한다: 가장 나쁜 조건의 오경보가 2%(8/400) 이하인 값 중 정확도 평균이 가장 높은 것.
없으면 오경보가 가장 적은 것. 학습은 난수 5001, 시험은 처음 쓰는 난수 4001~4003이다.

  python exp_wide_noise.py            합성 파형 (CPU 2개로 10분 안팎)
  python exp_wide_noise.py zenodo     Zenodo 계측 파형 (k는 segment_rule.K)
결과: results/wide_noise.csv, wide_noise_confusion.csv, wide_noise_k.csv
"""
import sys, os; sys.path.insert(0, '.')
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import RandomForestClassifier
import pq_signal as P, adaptive_rule as AR, segment_rule as SR, exp_shape_switch as E

KIND = {'white': '고른 잡음', 'pink': '저주파 잡음', 'impulse': '튀는 잡음', 'brown': '더 느린 저주파 잡음', 'mixed': '세 잡음 섞음'}
FEATS = ['amp', 'length', 'sd', 'thd', 'slope', 'mod_c', 'mod_d', 'mod_sd', 'gain', 'noise']
M = ['전환식(z=3)', '전환식(z=0.75)', '여유 폭 연동', '구간 맞춤', 'RF 7특징', 'RF 구간특징']
KS = [3, 3.5, 4, 4.5, 5, 5.5, 6]


def noise(kind, sd, rng):
    if kind == 'brown':                                    # 전력이 1/f^2로 줄어드는 잡음
        F = np.fft.rfft(rng.normal(0, 1, P.N)); f = np.arange(len(F)); f[0] = 1
        x = np.fft.irfft(F/f, P.N); return x/x.std()*sd
    if kind == 'mixed': return sum(E.noise(k, sd/np.sqrt(3), rng) for k in ('white', 'pink', 'impulse'))
    return E.noise(kind, sd, rng)


def make(kind, snr, seed, n=400, **kw):
    """라벨 0~4 = 기존 5종, 5 = 크기가 10~20% 출렁이는 파형"""
    rng = np.random.default_rng(seed); X, y = [], []
    for lab in range(6):
        for _ in range(n):
            s = E.flicker(rng) if lab == 5 else E.clean(lab, rng, phase=True, **kw)
            X.append(s + noise(kind, np.sqrt((s**2).mean()/10**(snr/10)), rng)); y.append(lab)
    return np.array(X), np.array(y)


def feats(X):
    out = []
    for s in X:
        low = E.band_db(s) > E.SW; a = E.extract_v2(s) if low else AR.extract_adaptive(s)
        out.append((low, {k: a[k] for k in ('rms_min_c', 'rms_max_c', 'rms_sd', 'thd_c')}, SR.extract(s), AR.extract7(s)))
    return out


def job(a):
    X, y = make(*a[:4], **a[4]); return feats(X), y


def guard(a, k): return AR.classify(a, 'adaptive', max(0., k*a['rms_sd']-SR.MARGIN)/max(a['rms_sd'], 1e-12))[0]
def seg_mat(F): return np.array([[f[2][c] for c in FEATS] for f in F], float)


def predict(F, kg, ks, rf7, rfs):
    p = {M[0]: [AR.classify(a)[0] for _, a, _, _ in F],
         M[1]: [AR.classify(a, 'adaptive', .75 if l else 3.)[0] for l, a, _, _ in F],
         M[2]: [guard(a, kg) for _, a, _, _ in F], M[3]: [SR.classify(e, ks) for _, _, e, _ in F]}
    if rf7 is not None: p[M[4]] = rf7.predict(np.array([f[3] for f in F])); p[M[5]] = rfs.predict(seg_mat(F))
    return {k: np.array(v) for k, v in p.items()}


def run():
    ex = ProcessPoolExecutor(os.cpu_count()); base = ('white', 'pink', 'impulse')
    tune = [(k, s, 777, 400, {}) for k in base for s in (30, 20, 15, 12)]
    D = list(ex.map(job, tune)); rows = []
    for m, fn in ((M[2], lambda F, k: [guard(f[1], k) for f in F]), (M[3], lambda F, k: [SR.classify(f[2], k) for f in F])):
        for k in KS:
            R = [E.score(np.array(fn(F, k)), y) for F, y in D]
            rows.append(dict(방식=m, k=k, 정확도평균=np.mean([r['acc'] for r in R]), 최대오경보=max(r['fa'] for r in R), 미검출합=sum(r['miss'] for r in R)))
    T = pd.DataFrame(rows).round(4); T.to_csv('results/wide_noise_k.csv', index=False, encoding='utf-8-sig')
    print('[1] k 정하기 (난수 777)'); print(T.to_string(index=False)); K = {}
    for m in (M[2], M[3]):
        t = T[T.방식 == m]; ok = t[t.최대오경보 <= 8]
        K[m] = float((ok.sort_values('정확도평균') if len(ok) else t.sort_values(['최대오경보', '정확도평균'], ascending=[False, True])).iloc[-1].k)
    print('고른 k:', K)
    tr = list(ex.map(job, [(k, s, 5001+i*10+j, 20, {}) for i, k in enumerate(base) for j, s in enumerate((40, 30, 26, 22, 20, 18, 15))]))
    F = [f for d, _ in tr for f in d]; yt = np.concatenate([y for _, y in tr])
    rf = lambda A: RandomForestClassifier(200, random_state=0, n_jobs=1).fit(A, yt)
    rf7, rfs = rf(np.array([f[3] for f in F])), rf(seg_mat(F)); print('학습 파형', len(yt))
    cond = [('범위', k, s, {}) for k in base for s in (30, 20, 15, 12, 10)] + [('처음 보는 잡음', k, s, {}) for k in ('brown', 'mixed') for s in (20, 15, 12)]
    cond += [(nm, k, 20, kw) for nm, kw in (('주파수 60±0.2Hz', dict(df=.2)), ('배경 고조파 2~3%', dict(bg=True)), ('약한 고조파 6~9%', dict(weak=True))) for k in ('white', 'pink')]
    seeds = (4001, 4002, 4003); out = []; cm = []
    J = list(ex.map(job, [(k, s, sd, 400, kw) for _, k, s, kw in cond for sd in seeds]))
    print('[2] 시험 (난수 4001~4003). 정확도 5종 | 오경보/400 | 미검출/1600 | 출렁임을 정상으로/400 | 강하 상승 정전 고조파 정확도')
    for i, (nm, k, s, kw) in enumerate(cond):
        print(f'\n{nm} - {KIND[k]} {s}dB'); PP = [(predict(F, K[M[2]], K[M[3]], rf7, rfs), y) for F, y in J[3*i:3*i+3]]
        for m in M:
            R = [E.score(p[m], y) for p, y in PP]; g = lambda q: (min(r[q] for r in R), max(r[q] for r in R))
            C = sum(np.array([[((y == a) & (p[m] == b)).sum() for b in range(6)] for a in range(6)]) for p, y in PP)
            rc = np.diag(C)/C.sum(1); a, f, z, l = g('acc'), g('fa'), g('miss'), g('flk')
            print(f'  {m:12s} {a[0]:.3f}~{a[1]:.3f} | {f[0]}~{f[1]} | {z[0]}~{z[1]} | {l[0]}~{l[1]} | ' + ' '.join('%.2f' % v for v in rc[1:5]))
            out.append(dict(조건=nm, 잡음=KIND[k], SNR=s, 방식=m, 정확도_최소=a[0], 정확도_최대=a[1], 정확도=np.mean([r['acc'] for r in R]), 오경보_최소=f[0], 오경보_최대=f[1],
                            미검출_최소=z[0], 미검출_최대=z[1], 출렁임정상_최소=l[0], 출렁임정상_최대=l[1], **{n+'정확도': v for n, v in zip(('정상', '강하', '상승', '정전', '고조파', '출렁임'), rc)}))
            cm += [dict(조건=nm, 잡음=KIND[k], SNR=s, 방식=m, 실제=a_, 판정=b_, 건수=int(C[a_, b_])) for a_ in range(6) for b_ in range(6)]
    pd.DataFrame(out).round(4).to_csv('results/wide_noise.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(cm).to_csv('results/wide_noise_confusion.csv', index=False, encoding='utf-8-sig')


def zenodo():
    from scipy.signal import resample_poly
    d = pd.read_csv('data/PDQ_10c_Clasiffy_data.csv').to_numpy(np.float64); X = resample_poly(d[:, :-1], 5, 8, axis=1); n = d[:, -1].astype(int)
    MAP = {0: 0, 1: 2, 2: 1, 3: 4, 5: 3}; F = feats(X); P_ = {M[0]: np.array([AR.classify(f[1])[0] for f in F]), M[3]: np.array([SR.classify(f[2]) for f in F])}
    for m, p in P_.items():
        print(m); [print('  번호', c, '판정(정상 강하 상승 정전 고조파 출렁임)', np.bincount(p[n == c], minlength=6)) for c in range(10)]
        i = np.isin(n, list(MAP)); print('  5종 정확도(번호 뜻은 추정) %.4f' % np.mean(p[i] == np.array([MAP[c] for c in n[i]])))
    print('계측 파형에 잡음을 더함 (번호 0~5, 난수 4101). 정확도 5종 | 오경보/500 | 미검출/2000 | 4번을 정상으로/500')
    I = n <= 5; y = np.array([MAP.get(c, 5) for c in n[I]])
    for kind in ('white', 'pink', 'impulse'):
        for snr in (20, 15, 12):
            rng = np.random.default_rng(4101); G = feats([s + noise(kind, np.sqrt((s**2).mean()/10**(snr/10)), rng) for s in X[I]])
            Q = predict(G, 6., SR.K, None, None)
            for m in (M[0], M[1], M[3]): r = E.score(Q[m], y); print(f"  {KIND[kind]} {snr}dB {m:12s} {r['acc']:.3f} | {r['fa']} | {r['miss']} | {r['flk']}")


if __name__ == '__main__':
    zenodo() if 'zenodo' in sys.argv else run()
