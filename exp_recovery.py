"""
실제에 가까운 강하와 정전 복구 시험

[분류] 기준은 하나도 고치지 않고 파형만 바꾼다 (10주기, 유형당 200건 x 난수 8001~8003)
  네모 강하       : 지금까지 쓰던 모양. 비교용
  서서히 회복     : 떨어진 뒤 시정수 1~4주기로 회복
  위상 변화       : 강하 동안 위상이 10~60도 어긋났다가 돌아옴
  두 단계 강하    : 깊이가 다른 강하 두 개가 이어짐
  정전 후 회복    : 정전 뒤 0.5~0.9pu로 돌아와 시정수 0.5~3주기로 회복
[안정 시간] 60주기(1초) 파형. 정전 3~15주기, 돌아온 직후 0.5~0.9pu, 시정수 1~12주기 (난수 8201~8203)
파형의 범위는 모두 임의로 정했다. 강하 정답은 잡음 없는 파형의 반주기 실효값이 0.9pu 아래로 내려가는 것만 쓴다.
  python exp_recovery.py           합성 파형 (CPU 2개로 5~8분)
  python exp_recovery.py zenodo    Zenodo 정전 파형의 안정 시간
결과: results/recovery_class.csv, recovery_time.csv
"""
import sys, os; sys.path.insert(0, '.')
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import RandomForestClassifier
import pq_signal as P, adaptive_rule as AR, segment_rule as SR, surge_rule as G, exp_shape_switch as E, exp_wide_noise as W, recovery_time as T
N, SPC = P.N, SR.SPC; I = np.arange(N)/SPC
SHAPES = ['네모 강하', '서서히 회복', '위상 변화', '두 단계 강하', '정전 후 회복']
M = ['전환식(z=3)', '전환식(z=0.75)', '구간 맞춤', 'RF 구간특징']


def shape(k, rng, i=I):
    """(잡음 없는 파형, 가장 낮은 전압, 정답)"""
    while True:
        a, d, t1 = rng.uniform(.1, .9), rng.uniform(.5, 5), rng.uniform(.5, 4); A = np.ones(len(i)); ph = np.zeros(len(i)); m = (i >= t1) & (i < t1+d); lab = 1
        A[m] = 1-a; low = 1-a
        if k == 1: q = i >= t1+d; A[q] = 1-a*np.exp(-(i[q]-t1-d)/rng.uniform(1, 4))
        if k == 2: ph[m] = np.deg2rad(rng.uniform(10, 60))*rng.choice([-1, 1])
        if k == 3: b = rng.uniform(.1, .9); q = (i >= t1+d) & (i < t1+d+rng.uniform(.5, 4)); A[q] = 1-b; low = 1-max(a, b)
        if k == 4:
            a = rng.uniform(.9, 1); A[m] = 1-a; low = 1-a; q = i >= t1+d; A[q] = 1-rng.uniform(.1, .5)*np.exp(-(i[q]-t1-d)/rng.uniform(.5, 3)); lab = 3
        s = A*np.sin(2*np.pi*i+ph+rng.uniform(0, 2*np.pi))
        if AR.moving_rms(s, 32).min() < .9: return s, low, lab


def job(a):
    k, kind, snr, seed = a; rng = np.random.default_rng(seed*10+k); X, L, y = [], [], []
    for _ in range(200):
        s, low, lab = shape(k, rng); X.append(s+W.noise(kind, np.sqrt((s**2).mean()/10**(snr/10)), rng)); L.append(low); y.append(lab)
    F = W.feats(X); amp = np.array([f[2]['amp'] for f in F]); rm = np.array([f[1]['rms_min_c'] for f in F])
    return F, np.array(y), np.array(L), amp, rm, np.array([bool(G.find(x)) for x in X])


def job_time(a):
    kind, snr, seed, mode = a; rng = np.random.default_rng(seed); i = np.arange(60*SPC)/SPC; out = []
    for _ in range(100):
        t1, d, c, tau = rng.uniform(2, 6), rng.uniform(3, 15), rng.uniform(.1, .5), rng.uniform(1, 12); A = np.ones(len(i)); A[(i >= t1) & (i < t1+d)] = rng.uniform(0, .1); q = i >= t1+d; u = i[q]-t1-d
        if mode == '바로 회복': pass
        elif mode == '서서히 회복': A[q] = 1-c*np.exp(-u/tau)
        else: A[q] = 1-c*np.exp(-u/tau)*np.cos(2*np.pi*u/rng.uniform(6, 15))
        b = np.where(np.abs(A[q]-1) > T.BAND)[0]; true = T.ms(int(b[-1])+1) if len(b) else 0.
        s = A*np.sin(2*np.pi*i+rng.uniform(0, 2*np.pi)); sd = np.sqrt(.5/10**(snr/10)); n = np.concatenate([W.noise(kind, sd, rng) for _ in range(6)])
        r = T.measure(s+n); out.append((true, *((r['read_ms'], r['fit_ms'], T.ms(r['on'])-T.ms((t1+d)*SPC)) if r else (np.nan,)*3)))
    return np.array(out)


def run():
    ex = ProcessPoolExecutor(os.cpu_count()); base = ('white', 'pink', 'impulse')
    tr = list(ex.map(W.job, [(k, s, 5001+i*10+j, 20, {}) for i, k in enumerate(base) for j, s in enumerate((40, 30, 26, 22, 20, 18, 15))]))
    rf = RandomForestClassifier(200, random_state=0, n_jobs=1).fit(W.seg_mat([f for d, _ in tr for f in d]), np.concatenate([y for _, y in tr]))
    C = [(k, n, s) for n, s in (('white', 20), ('pink', 20), ('pink', 15), ('impulse', 20)) for k in range(5)]
    J = list(ex.map(job, [(*c, sd) for c in C for sd in (8001, 8002, 8003)])); out = []
    print('[1] 분류 (조건마다 600건). 맞힌 비율 / 정상으로 본 비율(미검출)'); last = None
    for i, (k, n, s) in enumerate(C):
        R = J[3*i:3*i+3]; F = [f for r in R for f in r[0]]; y, L, amp, rm, sg = [np.concatenate([r[j] for r in R]) for j in range(1, 6)]
        p = {M[0]: np.array([AR.classify(f[1])[0] for f in F]), M[1]: np.array([AR.classify(f[1], 'adaptive', .75 if f[0] else 3.)[0] for f in F]), M[2]: np.array([SR.classify(f[2]) for f in F]), M[3]: rf.predict(W.seg_mat(F))}
        if (n, s) != last: print(f'\n  {W.KIND[n]} {s}dB'); last = (n, s)
        et = f'최저 전압 오차 중앙값: 실효값 최소 {np.median(rm-L):+.3f}, 구간 맞춤 {np.median(amp-L):+.3f}pu | 서지로 잘못 봄 {sg.mean():.1%}'
        print(f'    {SHAPES[k]:8s} ' + '  '.join(f'{m} {np.mean(p[m] == y):.1%}/{np.mean(p[m] == 0):.1%}' for m in M) + ' | ' + et)
        for m in M: out.append(dict(잡음=W.KIND[n], SNR=s, 모양=SHAPES[k], 방식=m, 정답률=np.mean(p[m] == y), 미검출률=np.mean(p[m] == 0), 최저전압오차_실효값=np.median(rm-L), 최저전압오차_구간맞춤=np.median(amp-L), 서지로오판=sg.mean(), **{f'판정_{q}': int((p[m] == j).sum()) for j, q in enumerate(('정상', '강하', '상승', '정전', '고조파', '출렁임'))}))
    pd.DataFrame(out).round(4).to_csv('results/recovery_class.csv', index=False, encoding='utf-8-sig')
    C = [(n, s, m) for m in ('바로 회복', '서서히 회복', '출렁이며 회복') for n, s in (('white', 30), ('white', 20), ('pink', 20), ('impulse', 20))]
    J = list(ex.map(job_time, [(n, s, sd, m) for n, s, m in C for sd in (8201, 8202, 8203)])); out = []
    print('\n[2] 정전 복구 후 안정 시간 (조건마다 300건, ms). 오차의 중앙값 / 90%가 이 안에 듦')
    for i, (n, s, m) in enumerate(C):
        a = np.concatenate(J[3*i:3*i+3]); ok = ~np.isnan(a[:, 1]); a = a[ok]; e1, e2 = np.abs(a[:, 1]-a[:, 0]), np.abs(a[:, 2]-a[:, 0])
        d = dict(회복=m, 잡음=W.KIND[n], SNR=s, 측정됨=int(ok.sum()), 실제_중앙값=np.median(a[:, 0]), 곡선읽기_오차중앙값=np.median(e1), 곡선읽기_오차90=np.percentile(e1, 90), 식맞춤_오차중앙값=np.median(e2), 식맞춤_오차90=np.percentile(e2, 90), 복구시점_오차중앙값=np.median(np.abs(a[:, 3])))
        out.append(d); print(f"  {m} | {W.KIND[n]} {s}dB | 측정 {ok.sum()}/300 | 실제 중앙값 {d['실제_중앙값']:.0f} | 곡선에서 읽기 {d['곡선읽기_오차중앙값']:.1f}/{d['곡선읽기_오차90']:.1f} | 식 맞춤 {d['식맞춤_오차중앙값']:.1f}/{d['식맞춤_오차90']:.1f} | 복구 시점 오차 {d['복구시점_오차중앙값']:.1f}")
    pd.DataFrame(out).round(3).to_csv('results/recovery_time.csv', index=False, encoding='utf-8-sig')


def zenodo():
    from scipy.signal import resample_poly
    d = pd.read_csv('data/PDQ_10c_Clasiffy_data.csv').to_numpy(np.float64); X = resample_poly(d[d[:, -1] == 5][:, :-1], 5, 8, axis=1); out = []
    for x in X:
        A = AR.moving_rms(x, 32); b = np.where(A < .9)[0]
        if b[-1] < N-32-4*SPC: out.append(T.measure(x))     # 복구 뒤 4주기 이상 남은 기록만
    f = np.array([(q['fit_ms'], q['read_ms'], q['first']/q['final']) for q in out if q]); print(f'Zenodo 5번(정전, 번호 뜻은 추정) {len(X)}개 중 복구 뒤 4주기 이상 남은 {len(out)}개, 측정됨 {len(f)}개')
    for i, nm in enumerate(('식 맞춤 안정 시간 ms', '곡선에서 읽은 안정 시간 ms', '돌아온 직후 전압 / 최종 전압')): print(f'  {nm}: 중앙값 {np.median(f[:, i]):.2f}, 5~95% {np.percentile(f[:, i], 5):.2f}~{np.percentile(f[:, i], 95):.2f}')


if __name__ == '__main__': zenodo() if 'zenodo' in sys.argv else run()
