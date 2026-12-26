"""
현장 기록 시험 - OscGrid (실제 변전소 기록, 라벨 480건)

자료: Evdakov 외, OscGrid, https://doi.org/10.6084/m9.figshare.28465427
받은 압축 파일을 data/oscgrid 아래에 풀어 둔다 (Labeled_raw_v... 폴더의 .cfg/.dat). 자료는 저장소에 올리지 않는다.
필요: pip install comtrade

기록 다루기
  재표본화 : 한 주기 64점으로 맞춘다. 원래 한 주기 점 수가 64보다 적으면 담긴 차수까지만 잡음 추정에 쓴다
  1pu      : 라벨이 없는 구간의 주기별 전압 크기 중앙값. 기록에 정격이 없어 기록 스스로를 기준으로 한다
  신호     : 상전압(A, B, C)과 선간전압(AB, BC, CA)을 따로 본다. 선간전압이 없으면 상전압의 차로 만든다
             비접지 계통의 1선 지락은 상전압만 크게 흔들고 선간전압은 거의 그대로다
  창       : 10주기. 라벨 구간은 시작 3주기 전부터 하나, 라벨 없는 구간은 신호당 최대 3개
정답 두 가지
  원본 판독   : 잡음을 더하기 전 파형의 반주기 실효값과 왜형률을 0.1/0.9/1.1pu, 0.05로 읽은 것
                -> 고정 규칙과 같은 정의라서 원본에서 고정 규칙은 늘 100%다. 비교는 잡음을 더한 뒤에만 뜻이 있다
  OscGrid 라벨: 분류 기준이 달라 정확도로 쓰지 않고, 라벨별로 어떤 판정이 나오는지만 센다
기준은 하나도 새로 정하지 않는다 (k=5 그대로). 잡음 난수 9601.

  python exp_oscgrid.py look    자료 구성만 확인 (먼저 실행)
  python exp_oscgrid.py         시험
결과: results/oscgrid_label.csv, oscgrid_noise.csv, oscgrid_depth.csv
"""
import sys, os, re, glob, warnings; sys.path.insert(0, '.'); warnings.filterwarnings('ignore')
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.signal import resample_poly
from fractions import Fraction
import adaptive_rule as AR, baseline, segment_rule as SR, depth_rule as D, exp_wide_noise as W, exp_shape_switch as E
N, SPC = SR.N, SR.SPC; ROOT = 'data/oscgrid'; KO = ['정상', '강하', '상승', '정전', '고조파', '출렁임']
NAME = re.compile(r'^U\s*\|\s*(BusBar|CableLine)-(\d+)\s*\|\s*phase:\s*(A|B|C|AB|BC|CA)$'); ML = re.compile(r'^MLsignal_(\d+)_([\d_]+)$')
LAB = [('2_3', '전압 강하'), ('2_1', '1선 지락'), ('3_3', '지락/단락 고장'), ('3_4_2', '전압 회로 단선'), ('3_6', '전원 상실'), ('2_5', '전압 흔들림'), ('2_4', '전류 흔들림'), ('1', '조작(투입/차단/기동)')]


def files():
    f = sorted(glob.glob(ROOT+'/**/*.cfg', recursive=True)+glob.glob(ROOT+'/**/*.CFG', recursive=True)); f = sorted(set(map(os.path.normpath, f)))
    lab = [q for q in f if 'unlabeled' not in q.lower()]; return lab


def load(path):
    import comtrade
    base = path[:-4]; dat = next((base+e for e in ('.dat', '.DAT') if os.path.exists(base+e)), None)
    if dat is None: raise FileNotFoundError('dat 없음')
    r = comtrade.load(path, dat); return r


def group(codes):
    """가장 구체적인 전압 라벨부터 하나를 고른다"""
    for c, n in LAB:
        if any(q == c or q.startswith(c+'_') for q in codes): return n
    return '기타'


def windows(path):
    """[(파일, 종류, 라벨, 신호, 담긴 차수, 파형 640점)], 못 쓴 까닭"""
    try: r = load(path)
    except Exception as e: return [], '읽기 실패: '+type(e).__name__
    fs, f0 = float(r.cfg.sample_rates[0][0]), float(r.cfg.frequency); a = {n.strip(): np.asarray(v, float) for n, v in zip(r.analog_channel_ids, r.analog)}
    ml = {}
    for n, v in zip(r.status_channel_ids, r.status):
        m = ML.match(n.strip())
        if m: ml.setdefault(m[1], {})[m[2]] = np.asarray(v) > 0
    for n, v in a.items():
        m = ML.match(n)
        if m: ml.setdefault(m[1], {})[m[2]] = v > 0
    if fs <= 0 or f0 <= 0: return [], '표본 주파수 없음'
    q = Fraction(SPC*f0/fs).limit_denominator(200); top = 31 if fs/f0 >= 64 else int(fs/f0/2)-2; S = {}; why = '전압 신호 없음'
    for n, v in a.items():
        m = NAME.match(n)
        if m: S.setdefault((m[1], m[2]), {})[m[3]] = v
    out = []
    for (kind, bus), P in S.items():
        if all(p in P for p in 'ABC'):
            for x, y in ('AB', 'BC', 'CA'): P.setdefault(x+y, P[x]-P[y])
        L = ml.get(bus, {}); n0 = len(next(iter(P.values()))); any_ml = np.any([v for v in L.values()], axis=0) if L else np.zeros(n0, bool)
        for ph, v in P.items():
            if not np.isfinite(v).all(): why = '빈 값'; continue
            v = v-np.median(v); x = resample_poly(v, q.numerator, q.denominator); g = lambda b: np.interp(np.arange(len(x))*q.denominator/q.numerator, np.arange(n0), b.astype(float)) > .5
            M = g(any_ml); nc = len(x)//SPC
            if nc < 10: why = '10주기보다 짧음'; continue
            i = np.arange(nc*SPC); z = (x[:nc*SPC]*np.exp(-2j*np.pi*i/SPC)).reshape(nc, SPC).mean(1); A = 2*np.abs(z); free = ~M[:nc*SPC].reshape(nc, SPC).any(1)
            if free.sum() < 3: why = '라벨 없는 구간이 3주기보다 짧음'; continue
            u = np.median(A[free])
            if u <= 0 or u < .3*np.percentile(A, 95): why = '1pu를 정할 수 없음'; continue
            x = x/u; sig = '상전압' if len(ph) == 1 else '선간전압'; tag = f'{kind}-{bus}-{ph}'
            e = np.diff(np.r_[0, M.astype(int), 0]); st, en = np.where(e == 1)[0], np.where(e == -1)[0]; last = -N
            for s0, e0 in zip(st, en):
                if s0 < last+N: continue
                b = int(np.clip(s0-3*SPC, 0, len(x)-N)); w = slice(b, b+N); codes = [c for c, v2 in L.items() if g(v2)[w].any()]; last = b
                out.append((os.path.basename(path), group(codes), ','.join(sorted(codes)), sig, tag, top, x[w]))
            k = 0
            for b in range(0, len(x)-N+1, N):
                if k < 3 and not M[b:b+N].any(): out.append((os.path.basename(path), '라벨 없음', '', sig, tag, top, x[b:b+N])); k += 1
    return out, None if out else why


def look():
    F = files(); print('라벨 기록 파일', len(F))
    if not F: print('data/oscgrid 아래에서 .cfg를 찾지 못했습니다. 압축을 풀었는지 확인하세요.'); return
    c = Counter(); sigs = Counter(); mls = Counter(); T = []; bad = Counter()
    for p in F:
        try: r = load(p)
        except Exception as e: bad[type(e).__name__+' '+str(e)[:60]] += 1; continue
        fs, f0 = r.cfg.sample_rates[0][0], r.cfg.frequency; c[(f0, fs, r.ft)] += 1; T.append(r.total_samples/fs)
        ids = [n.strip() for n in list(r.analog_channel_ids)+list(r.status_channel_ids)]
        for n in set(re.sub(r'-\d+', '-#', n) for n in ids if n.startswith('U')): sigs[n] += 1
        for n in set(re.sub(r'^MLsignal_\d+_', '', n) for n in ids if n.startswith('ML')): mls[n] += 1
    print('전원 주파수, 표본 주파수, 형식:', dict(c)); print('길이(초) 최소/중앙/최대: %.2f / %.2f / %.2f' % (min(T), np.median(T), max(T)) if T else ''); print('읽기 실패', dict(bad))
    print('전압 신호 이름'); [print('  ', n, k) for n, k in sorted(sigs.items())]; print('라벨 번호'); [print('  ', n, k) for n, k in sorted(mls.items())]


def reading(x):
    f = AR.extract7(x); return baseline.predict(f[None])[0], f


def job(a):
    x, top, kind, seed = a; rng = np.random.default_rng(seed)
    y = x if kind is None else x+W.noise(kind, np.sqrt((x**2).mean()/100), rng)
    e = SR.extract(y, top); low = E.band_db(y) > E.SW; s = E.extract_v2(y) if low else AR.extract_adaptive(y)
    return reading(y)[0], AR.classify(s, 'adaptive', 3.)[0], SR.classify(e), SR.classify(SR.extract(y)) if top < 30 else -1, e['amp']


def job_depth(a):
    x, kind, seed = a; rng = np.random.default_rng(seed); return D.lowest(x+W.noise(kind, np.sqrt((x**2).mean()/100), rng))


def run():
    F = files()
    if not F: look(); return
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        R = list(ex.map(windows, F, chunksize=4)); why = Counter(w for _, w in R if w); K = [k for o, _ in R for k in o]
        print('파일', len(F), '| 쓴 파일', sum(1 for o, _ in R if o), '| 못 쓴 까닭', dict(why))
        if not K: return
        d = pd.DataFrame([k[:6] for k in K], columns=['파일', '라벨', '번호', '전압', '신호', '차수']); X = [k[6] for k in K]
        rd = [reading(x) for x in X]; d['판독'] = [r[0] for r in rd]; d['최저'] = [r[1][0] for r in rd]; d['최고'] = [r[1][1] for r in rd]; d['왜형률'] = [r[1][5] for r in rd]
        near = (np.abs(d.최저-.9) < .02) | (np.abs(d.최저-.1) < .02) | (np.abs(d.최고-1.1) < .02) | (np.abs(d.왜형률-.05) < .005)
        print('창', len(d), '| 기준값 바로 옆(0.02pu, 왜형률 0.005 안)', int(near.sum()), '| 담긴 차수', dict(Counter(d.차수)))
        print('\n[1] 원본 파형. 라벨별 판정 수'); out = []
        J = list(ex.map(job, [(x, t, None, 0) for x, t in zip(X, d.차수)], chunksize=32)); d['구간'] = [j[2] for j in J]; d['전환'] = [j[1] for j in J]
        for v in ('상전압', '선간전압'):
            for l in ['라벨 없음']+[n for _, n in LAB]+['기타']:
                g = d[(d.전압 == v) & (d.라벨 == l)]
                if not len(g): continue
                a, b, s = (np.bincount(g[c], minlength=6) for c in ('판독', '구간', '전환')); print(f'  {v} {l} (파일 {g.파일.nunique()}, 창 {len(g)})')
                for n, q in (('원본 판독', a), ('구간 맞춤', b), ('전환식', s)):
                    print(f'    {n} ', ' '.join(f'{k} {i}' for k, i in zip(KO, q))); out.append(dict(전압=v, 라벨=l, 파일=g.파일.nunique(), 창=len(g), 방식=n, **dict(zip(KO, map(int, q)))))
        pd.DataFrame(out).to_csv('results/oscgrid_label.csv', index=False, encoding='utf-8-sig')
        print('\n[2] 현장 파형 + 20dB 잡음. 정답은 원본 판독. 기준값 바로 옆은 뺌'); print('  정확도 | 오경보/정상 | 미검출/이상 | 강하 상승 정전 고조파 정확도'); ok = ~near.to_numpy(); out = []; y = d.판독.to_numpy()
        for kind in ('white', 'pink', 'impulse'):
            J = np.array([j[:4] for j in ex.map(job, [(x, t, kind, 9601*100000+i) for i, (x, t) in enumerate(zip(X, d.차수))], chunksize=32)])
            for c, m in enumerate(('고정 규칙', '전환식(z=3)', '구간 맞춤', '구간 맞춤(차수 제한 없음)')):
                for v in ('상전압', '선간전압'):
                    i = ok & (d.전압 == v).to_numpy() & (J[:, c] >= 0); p, t = J[i, c], y[i]
                    if not len(p): continue
                    rc = [f'{np.mean(p[t == k] == k):.2f}({np.sum(t == k)})' if (t == k).any() else '-' for k in (1, 2, 3, 4)]; fa, nn, ms, ne = ((t == 0) & (p != 0)).sum(), (t == 0).sum(), ((t > 0) & (p == 0)).sum(), (t > 0).sum()
                    print(f'  {W.KIND[kind]} {v} {m:14s} {np.mean(p == t):.3f} | {fa}/{nn} | {ms}/{ne} | '+' '.join(rc)); out.append(dict(잡음=W.KIND[kind], 전압=v, 방식=m, 정확도=round(float(np.mean(p == t)), 4), 오경보=int(fa), 정상=int(nn), 미검출=int(ms), 이상=int(ne)))
        pd.DataFrame(out).to_csv('results/oscgrid_noise.csv', index=False, encoding='utf-8-sig')
        i = np.where((d.판독 == 1) & (d.전압 == '선간전압'))[0]; print('\n[3] 선간전압 강하의 최저 전압 (정답: 원본 반주기 실효값 최소). 강하', len(i), '개, 파일', d.파일[i].nunique()); out = []
        i = i if len(i) <= 400 else np.sort(np.random.default_rng(9602).choice(i, 400, replace=False))
        if len(i):
            true = d.최저.to_numpy()[i]
            for kind in ('white', 'pink'):
                sd = [9601*100000+int(k) for k in i]; A = np.array([j[4] for j in ex.map(job, [(X[k], d.차수[k], kind, s) for k, s in zip(i, sd)], chunksize=8)]); B = np.array(list(ex.map(job_depth, [(X[k], kind, s) for k, s in zip(i, sd)], chunksize=8)))
                for m, e in (('구간 맞춤', A), ('모양 고름', B)):
                    r = dict(잡음=W.KIND[kind], 방식=m, 개수=len(i), 평균차=round(float(np.mean(e-true)), 4), 절대오차=round(float(np.mean(np.abs(e-true))), 4), 절대오차95=round(float(np.percentile(np.abs(e-true), 95)), 4)); out.append(r); print(' ', r)
            pd.DataFrame(out).to_csv('results/oscgrid_depth.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__': look() if 'look' in sys.argv else run()
