"""
최저 전압 보정 - 강하가 실제로 어디까지 떨어졌는지 읽기

구간 맞춤은 이벤트 구간 전체를 평균하므로, 서서히 회복되거나 두 단계인 강하는 실제보다 얕게 읽는다.
세 가지 모양을 맞춰 보고, 한 구간보다 뚜렷이 더 맞을 때만 다른 모양의 바닥 값을 쓴다.
  한 구간    : 구간 하나의 전압이 일정 (segment_rule)
  두 단계    : 이어진 두 구간의 전압이 각각 일정 -> 더 낮은 쪽
  서서히 회복 : 바닥 구간 뒤에 지수로 회복 -> 바닥 구간
기준 GAIN : N x ln(오차 비)가 이 값을 넘어야 다른 모양을 쓴다. 난수 9777로 정했다 (exp_depth.py)
판정 이름(강하, 정전 등)은 바꾸지 않고 보고하는 최저 전압만 바꾼다.
"""
import numpy as np
import segment_rule as SR
N, SPC, MINL = SR.N, SR.SPC, SR.MINL
GAIN = 120
STEP = 8; _g = np.arange(0, N+1, STEP)
_SS, _CC, _SC, _s, _c = SR._SS, SR._CC, SR._SC, SR._s, SR._c
_t = np.array([(a, b, c) for a in _g for b in _g for c in _g if b-a >= MINL and c-b >= MINL and N-(c-a) >= MINL])
TAU = np.array([.5, .8, 1.3, 2., 3.2, 5.])*SPC


def _piece(S, C, a, b): return SR._fit(_SS[b]-_SS[a], _SC[b]-_SC[a], _CC[b]-_CC[a], S[b]-S[a], C[b]-C[a])


def _two(S, C, T):
    a, b, c = T.T; p1, q1, e1 = _piece(S, C, a, b); p2, q2, e2 = _piece(S, C, b, c)
    _, _, e0 = SR._fit(_SS[-1]-_SS[c]+_SS[a], _SC[-1]-_SC[c]+_SC[a], _CC[-1]-_CC[c]+_CC[a], S[-1]-S[c]+S[a], C[-1]-C[c]+C[a])
    k = int(np.argmax(e0+e1+e2)); return float((e0+e1+e2)[k]), T[k], (np.hypot(p1[k], q1[k]), np.hypot(p2[k], q2[k]))


def two_step(x, S, C):
    e, t, _ = _two(S, C, _t)
    for d in (4, 2, 1):
        o = np.array(np.meshgrid(*[[-d, 0, d]]*3)).reshape(3, -1).T; T = t+o
        T = T[(T[:, 0] >= 0) & (T[:, 2] <= N) & (T[:, 1]-T[:, 0] >= MINL) & (T[:, 2]-T[:, 1] >= MINL) & (N-T[:, 2]+T[:, 0] >= MINL)]
        for _ in range(2): e, t, A = _two(S, C, T)
    a, b, c = t; L = (b-a, c-b); k = int(np.argmin(A)); return e, float(A[k]), int(L[k])


def _decay(x, S, C, t1, t2, tau):
    """바닥 [t1, t2)와 그 밖(회복 항 포함)을 따로 맞춘다. t1은 배열"""
    n = np.arange(t2, N); e = np.exp(-(n-t2)/tau); s, c = _s[t2:], _c[t2:]; xe = x[t2:]*e
    es, ec = xe@s, xe@c; ss, sc, cc = (e*s*s).sum(), (e*s*c).sum(), (e*c*c).sum(); e2 = e*e; ss2, sc2, cc2 = (e2*s*s).sum(), (e2*s*c).sum(), (e2*c*c).sum()
    p, q, e1 = _piece(S, C, t1, t2); o = lambda Q: Q[-1]-Q[t2]+Q[t1]; M = len(t1); G = np.zeros((M, 4, 4)); h = np.zeros((M, 4))
    G[:, 0, 0], G[:, 0, 1], G[:, 1, 1] = o(_SS), o(_SC), o(_CC); G[:, 1, 0] = G[:, 0, 1]
    B = np.array([[ss, sc], [sc, cc]]); G[:, :2, 2:] = B; G[:, 2:, :2] = B; G[:, 2:, 2:] = [[ss2, sc2], [sc2, cc2]]
    h[:, 0], h[:, 1], h[:, 2], h[:, 3] = o(S), o(C), es, ec
    z = np.linalg.solve(G+1e-9*np.eye(4), h[..., None])[..., 0]; return e1+(z*h).sum(1), np.hypot(p, q)


def plateau_decay(x, S, C, a0):
    best = (-1,)
    def scan(T1, T2, TT):
        nonlocal best
        for t2 in T2:
            t1 = T1[(T1 >= 0) & (T1 <= t2-MINL)]
            if not len(t1) or t2 > N-MINL: continue
            for tau in TT:
                e, A = _decay(x, S, C, t1, t2, tau); k = int(np.argmax(e))
                if e[k] > best[0]: best = (float(e[k]), float(A[k]), int(t1[k]), int(t2), tau)
    scan(np.arange(max(a0-48, 0), a0+49, 8), _g[(_g >= max(a0-48, 0)+MINL) & (_g <= N-MINL)], TAU)
    if best[0] < 0: return -1, 1., MINL
    for d in (4, 2, 1): _, _, t1, t2, tau = best; scan(np.arange(t1-d, t1+d+1, d), (t2-d, t2, t2+d), (tau/1.2, tau, tau*1.2) if d > 1 else (tau/1.08, tau, tau*1.08))
    return best[0], best[1], best[3]-best[2]


def fits(sig):
    """세 모양의 (최저 전압, 한 구간 대비 이득)"""
    x = SR.despike(np.asarray(sig, float)); x = x-x.mean(); f = SR.extract(sig); S, C = SR._cum(x*_s), SR._cum(x*_c); a, b, _, _, fit = SR.segment(x)
    r0 = max(((x-fit)**2).sum(), 1e-9); tot = (x*x).sum(); db = lambda A, L: float(np.sqrt(max(A*A-2*SR._amp_sd(f['p1'], f['slope'], L)**2, 0)))
    e2, A2, L2 = two_step(x, S, C); e3, A3, L3 = plateau_decay(x, S, C, a if a > 0 else b)
    g = lambda e: N*np.log(r0/max(tot-e, 1e-9)); return dict(one=f['amp'], two=db(A2, L2), slow=db(A3, L3), g2=g(e2), g3=g(e3))


def pick(f, gain=None):
    gain = GAIN if gain is None else gain
    if max(f['g2'], f['g3']) <= gain: return f['one']
    return f['two'] if f['g2'] > f['g3'] else f['slow']


def lowest(sig): return pick(fits(sig))
