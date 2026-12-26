"""
구간 맞춤 판정 - 넓은 잡음 범위에서 쓰기 위한 규칙

기존: 반주기 실효값의 최솟값/최댓값 한 점으로 판정한다. 긴 이벤트도 한 점만 본다.
여기: '한 구간만 전압이 다른 60Hz 정현파'를 파형에 맞추고, 그 구간 전체의 전압 크기로 판정한다.
      구간이 길수록 잡음이 평균으로 줄어든다. 기준 0.1/0.9/1.1pu, 왜형률 0.05는 그대로다.

  0) 튀는 값 제거 : 이웃 표본의 중앙값에서 크게 벗어난 드문 표본만 바꾼다
  1) 구간 찾기   : 시작, 끝을 바꿔 가며 안쪽/바깥쪽에 60Hz 성분을 최소제곱으로 맞춰 오차가 가장 작은 구간
  2) 전압 크기   : 1.0pu에서 더 많이 벗어난 쪽 구간의 60Hz 크기 (잡음이 키우는 몫은 뺀다)
  3) 잡음 크기   : 남은 오차의 짝수차 성분으로 60Hz 근처 잡음을 추정한다 (잡음의 주파수 기울기 포함)
  4) 여유 폭     : max(0, k x 전압 추정 흔들림 - MARGIN). 정상과 기준 사이에 이미 있는 거리를 먼저 쓴다
  5) 고조파      : 주기별 스펙트럼을 위상까지 맞춰 평균한다. 고조파는 남고 잡음은 줄어든다
  6) 출렁임      : '한 구간만 다른 파형'보다 '크기가 5~25Hz로 출렁이는 파형'이 더 잘 맞고
                   그 최소/최대가 0.9/1.1pu를 넘으면 출렁임(라벨 5)으로 판정한다. 플리커 평가(Pst)는 아니다

한계: 서지처럼 한 번 크게 튀는 과도 현상은 0)에서 잡음으로 지워져 정상으로 판정될 수 있다.
"""
import numpy as np
import baseline
N, SPC, NC = 640, 64, 10
_i = np.arange(N); _s, _c = np.sin(2*np.pi*_i/SPC), np.cos(2*np.pi*_i/SPC)
_cum = lambda x: np.r_[0., np.cumsum(x)]
_SS, _CC, _SC = _cum(_s*_s), _cum(_c*_c), _cum(_s*_c)
MINL = 32                       # 가장 짧은 구간 = 반주기
MARGIN = 0.08                   # 정상 범위(0.98~1.02pu)에서 기준(0.9/1.1pu)까지 거리
FLUCT = 5                       # 출렁임. 기존 5종에 없는 새 라벨
K = 5.0                         # 난수 777로 정함: 가장 나쁜 조건의 오경보 2% 이하 중 정확도 최고 (exp_wide_noise.py)


def _pairs(step):
    g = np.arange(0, N+1, step); a, b = np.meshgrid(g, g, indexing='ij')
    ok = (b-a >= MINL) & (N-(b-a) >= MINL); return a[ok], b[ok]
_A, _B = _pairs(4)


def _fit(ss, sc, cc, xs, xc):
    det = ss*cc - sc*sc; p = (cc*xs - sc*xc)/det; q = (ss*xc - sc*xs)/det
    return p, q, p*xs + q*xc    # 계수 2개, 설명한 에너지


def _search(S, C, a, b):
    gs, gc, gx = _SS[b]-_SS[a], _CC[b]-_CC[a], _SC[b]-_SC[a]; xs, xc = S[b]-S[a], C[b]-C[a]
    p, q, e1 = _fit(gs, gx, gc, xs, xc)
    p2, q2, e2 = _fit(_SS[-1]-gs, _SC[-1]-gx, _CC[-1]-gc, S[-1]-xs, C[-1]-xc)
    k = int(np.argmax(e1+e2)); return int(a[k]), int(b[k]), (p[k], q[k]), (p2[k], q2[k])


def segment(x):
    S, C = _cum(x*_s), _cum(x*_c); a, b, *_ = _search(S, C, _A, _B)
    d = np.arange(-3, 4); aa, bb = [v.ravel() for v in np.meshgrid(a+d, b+d)]
    L = bb-aa; ok = (aa >= 0) & (bb <= N) & (L >= MINL) & (N-L >= MINL)
    a, b, i, o = _search(S, C, aa[ok], bb[ok])
    m = np.zeros(N, bool); m[a:b] = True
    fit = np.where(m, i[0]*_s + i[1]*_c, o[0]*_s + o[1]*_c)
    return a, b, np.hypot(*i), np.hypot(*o), fit


# 전압 추정값의 분산 / 60Hz 칸 잡음 전력. 짧은 구간일수록 낮은 주파수 잡음이 많이 새어 들어온다
_SL = np.arange(-2.5, 0.01, 0.25); _LEN = np.array([32, 40, 48, 64, 96, 128, 192, 256, 384, 512, 608])
def _var_table():
    T = np.zeros((len(_SL), len(_LEN))); j = np.arange(1, 321)/10.          # 6Hz 간격, 60Hz의 배수로 표시
    for n, L in enumerate(_LEN):
        W = np.zeros(320)
        for ph in np.arange(8)*np.pi/8:
            w = np.zeros(N); w[:L] = np.sin(2*np.pi*np.arange(L)/SPC+ph); w[:L] /= (w[:L]**2).sum()
            W += np.abs(np.fft.rfft(w))[1:321]**2/8
        for m, a in enumerate(_SL): T[m, n] = (j**a*W).sum()
    return T*(SPC/4)*(2/N)              # 칸 전력 p = 4 s^2/64 -> 표본 분산 s^2, 단측 스펙트럼 합 -> 분산
_VT = _var_table()
def _amp_sd(p1, sl, L):
    row = np.array([np.interp(np.clip(sl, _SL[0], 0), _SL, _VT[:, n]) for n in range(len(_LEN))])
    return float(np.sqrt(p1*np.interp(L, _LEN, row)))


_FM = np.arange(5, 25.1, 1.); _tt = _i/(60.*SPC)
_MC, _MS = np.cos(2*np.pi*_FM[:, None]*_tt), np.sin(2*np.pi*_FM[:, None]*_tt)
def modulation(x):
    """크기가 출렁이는 정현파 맞추기. (설명한 에너지, 중심 크기, 출렁임 폭)"""
    p, q, e0 = _fit(_SS[-1], _SC[-1], _CC[-1], x@_s, x@_c); A = np.hypot(p, q)
    if A < 1e-6: return 0., 0., 0.
    c = (p*_s+q*_c)/A; B = np.stack([np.broadcast_to(c, _MC.shape), _MC*c, _MS*c], 1)
    G = B@B.transpose(0, 2, 1); h = B@x; co = np.linalg.solve(G, h[..., None])[..., 0]
    e = (co*h).sum(1); k = int(np.argmax(e)); return float(e[k]), float(co[k, 0]), float(np.hypot(co[k, 1], co[k, 2]))


def despike(x):
    """이웃 5개 표본의 중앙값에서 크게 벗어난 드문 표본(5% 이하)만 중앙값으로 바꾼다."""
    for _ in range(2):
        m = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(x, 2, mode='edge'), 5), axis=1)
        d = np.abs(x-m); bad = d > max(6*1.4826*np.median(d), 0.05)
        if not 0 < bad.sum() <= 0.05*N: break
        x = np.where(bad, m, x)
    return x


def extract(sig, top=31):
    """top: 기록에 실제로 담긴 가장 높은 차수. 한 주기 32점으로 잰 기록은 14를 준다 (16차 위가 비어 있어 잡음 추정이 틀어진다)"""
    x = np.asarray(sig, float); x = despike(x); x = x - x.mean()
    a, b, ai, ao, fit = segment(x)
    r = x-fit
    R = np.fft.rfft(r.reshape(NC, SPC), axis=1)*2/SPC; P2 = np.abs(R)**2
    ev = np.arange(2, min(top, 30)+1, 2); pe = np.maximum(P2[:, ev].mean(0), 1e-15)
    sl, ic = np.polyfit(np.log(ev), np.log(pe), 1); sl = min(sl, 0.)   # 고주파가 더 큰 쪽으로는 외삽하지 않음
    if sl == 0.: ic = np.log(pe).mean()
    pk = np.exp(ic + sl*np.log(np.arange(1, 32)))        # 1~31차 칸당 잡음 전력
    L = b-a; amp, L = (ai, L) if abs(ai-1) >= abs(ao-1) else (ao, N-L)
    sd = _amp_sd(pk[0], sl, L); amp = np.sqrt(max(amp*amp-2*sd*sd, 0))   # 잡음이 크기를 키우는 몫을 뺀다
    # 고조파: 기본파 위상 기울기(주파수 편차)를 맞춘 뒤 복소 평균
    Y = np.fft.rfft(x.reshape(NC, SPC), axis=1)*2/SPC; f = Y[:, 1]
    d = np.angle((f[1:]*np.conj(f[:-1])).sum()); k = np.arange(2, 16)
    H = (Y[:, 2:16]*np.exp(-1j*d*np.outer(np.arange(NC), k))).mean(0)
    A1 = max(np.abs((f*np.exp(-1j*d*np.arange(NC))).mean()), 1e-6)
    thd = np.sqrt(max((np.abs(H)**2).sum() - pk[1:15].sum()/NC, 0))/A1
    em, mc, md = modulation(x); es = float((fit*x).sum())
    return dict(p1=pk[0], mod_better=em > es, mod_c=mc, mod_d=md, mod_sd=np.sqrt(2)*_amp_sd(pk[0], sl, N-MINL), gain=em-es, amp=amp, length=L, start=a, end=b, sd=sd, thd=thd, slope=sl, noise=np.sqrt(pk.sum()/2))


def classify(e, k=None):
    k = K if k is None else k; g = max(0., k*e['sd']-MARGIN); A = e['amp']; LB = baseline.LABEL
    if e['mod_better']:                                  # 출렁임이 더 잘 맞을 때
        gm = max(0., k*e['mod_sd']-MARGIN)
        if e['mod_c']-e['mod_d'] < baseline.TH_SAG-gm or e['mod_c']+e['mod_d'] > baseline.TH_SWELL+gm: return FLUCT
        A = 1. if A > 0.5 else A
    if A < baseline.TH_INTERRUPT: return LB['interruption']
    if A < baseline.TH_SAG-g: return LB['sag']
    if A > baseline.TH_SWELL+g: return LB['swell']
    if e['thd'] > baseline.TH_THD: return LB['harmonic']
    return LB['normal']
