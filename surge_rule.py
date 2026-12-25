"""
서지 구분 - 한 번 크게 튀는 전압(서지)과 여기저기 작게 튀는 잡음을 나눈다

  1) 벗어난 크기 u : 아래 셋 중 가장 작은 값. 셋 모두에서 벗어나야 튄 것으로 본다
       앞 주기 같은 위상과의 차이, 뒤 주기 같은 위상과의 차이  -> 고조파처럼 반복되는 모양은 사라진다
       구간 맞춤 파형과의 차이                                -> 짧은 강하/상승은 사라진다
  2) 덩어리 : u가 max(T_MIN, 6 x 평소 흔들림)를 넘는 표본을 이웃끼리 묶는다
  3) 서지   : 꼭대기가 PEAK와 RATIO x 평소 흔들림 이상이고 폭이 W_MAX 이하인 덩어리 중
              폭이 W_MIN 이상이거나(잡음은 표본 하나씩 튄다), 튄 덩어리가 전체에 N_MAX개 이하인 것
  4) 서지를 앞뒤 주기 값으로 메운 뒤 segment_rule로 다시 판정한다. 서지와 강하가 함께 있으면 둘 다 알린다

한계: 표본 간격이 0.26ms라 이보다 훨씬 짧은 뇌서지(1.2/50us 등)는 제대로 기록되지 않는다.
"""
import numpy as np
import segment_rule as SR
N, SPC = SR.N, SR.SPC
T_MIN, W_MAX = 0.1, 24
PEAK, RATIO, W_MIN, N_MAX = 0.5, 8, 3, 2      # 난수 777로 정함: 서지로 잘못 보는 비율 0.5% 이하 중 검출률 최고 (exp_surge.py)


def deviation(x):
    p = np.r_[np.full(SPC, np.inf), x[SPC:]-x[:-SPC]]; q = np.r_[x[:-SPC]-x[SPC:], np.full(SPC, np.inf)]
    *_, fit = SR.segment(x-x.mean()); r = x-x.mean()-fit
    A = np.abs(np.stack([p, q, r])); k = A.argmin(0); u = np.stack([p, q, r])[k, np.arange(N)]
    u[:3] = 0; u[-3:] = 0; return u


def clusters(u):
    """(덩어리 목록 [시작, 끝, 꼭대기, 이어진 폭], 평소 흔들림). 이어진 폭은 같은 방향으로 연속해서 넘은 표본 수"""
    a = np.abs(u); base = 1.4826*np.median(a); th = max(T_MIN, 6*base); g = np.sign(u)*(a > th); out = []; i = 0
    while i < N:
        if g[i] == 0: i += 1; continue
        j = i
        while j < N and g[j] == g[i]: j += 1
        out.append((i, j, float(a[i:j].max()), j-i)); i = j
    return out, base


def pick(cb, peak=None, ratio=None, wmin=None, nmax=None):
    c, base = cb; peak = PEAK if peak is None else peak; ratio = RATIO if ratio is None else ratio
    wmin = W_MIN if wmin is None else wmin; nmax = N_MAX if nmax is None else nmax
    return [q for q in c if q[2] >= max(peak, ratio*base) and q[3] <= W_MAX and (q[3] >= wmin or len(c) <= nmax)]


def find(x): return pick(clusters(deviation(np.asarray(x, float))))


def remove(x, S):
    y = x.copy()
    for a, b, *_ in S:
        a, b = max(a-2, 0), min(b+2, N); i = np.arange(a, b)
        v = [x[i+d] for d in (-SPC, SPC) if i[0]+d >= 0 and i[-1]+d < N]; y[a:b] = np.mean(v, 0)
    return y


def judge(x):
    """(서지 목록, 서지를 뺀 나머지의 판정)"""
    x = np.asarray(x, float); S = find(x); return S, SR.classify(SR.extract(remove(x, S) if S else x))
