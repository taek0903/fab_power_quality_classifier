"""
정전 복구 후 안정 시간 측정

안정 시간 = 전압이 돌아온 순간부터, 최종 전압의 +-5% 안에 들어가 다시 벗어나지 않을 때까지.
5%는 features.py가 정상 범위로 쓰는 값(EVENT_BAND)이다.

  read : 한 주기 창으로 구한 전압 크기 곡선에서 바로 읽는다
  fit  : 돌아온 뒤 전압을 '최종값 - 부족분 x exp(-t/시정수)'로 맞추고 식으로 계산한다. 잡음이 평균으로 줄어든다
         출렁이며 돌아오는 식(부족분 x exp(-t/시정수) x cos)도 맞춰 보고, 뚜렷이 더 잘 맞을 때만 그 식을 쓴다
         (기준 n x ln(오차 비) > GAIN. 난수 8777로 정함)
기록이 끝날 때까지 안정되지 않으면 settled=False다. 길이 제한은 없지만 정전이 한 번 있는 60Hz 파형을 가정한다.
"""
import numpy as np
from segment_rule import despike as _despike, SPC
BAND = 0.05
TAUS = np.geomspace(0.2, 60, 60)*SPC                      # 시정수 후보: 0.2~60주기
GAIN = 100
ms = lambda n: n/SPC/60*1000


def level(x):
    """한 주기 창으로 구한 60Hz 크기. i번째 값은 표본 i-32 ~ i+31을 본다"""
    i = np.arange(len(x)); z = np.r_[0, np.cumsum(x*np.exp(-2j*np.pi*i/SPC))]; n = len(x)
    a = np.clip(i-SPC//2, 0, n-SPC); return np.abs(z[a+SPC]-z[a])*2/SPC


def _solve(x, on, tau):
    i = np.arange(len(x)); s, c = np.sin(2*np.pi*i/SPC), np.cos(2*np.pi*i/SPC); t = i[on:]-on; e = np.exp(-t/tau)
    B = np.c_[s[on:], c[on:], e*s[on:], e*c[on:]]; q, *_ = np.linalg.lstsq(B, x[on:], rcond=None)
    return ((x[on:]-B@q)**2).sum(), q


def _solve_osc(x, on, tau, per):
    i = np.arange(on, len(x)); s, c = np.sin(2*np.pi*i/SPC), np.cos(2*np.pi*i/SPC); t = i-on; e = np.exp(-t/tau); u, v = e*np.cos(2*np.pi*t/per), e*np.sin(2*np.pi*t/per)
    B = np.c_[s, c, u*s, u*c, v*s, v*c]; q = np.linalg.solve(B.T@B+1e-9*np.eye(6), B.T@x[on:]); return ((x[on:]-B@q)**2).sum(), q


def _fit_osc(x, on):
    best = None; T0, P0 = np.geomspace(.7, 30, 9)*SPC, np.geomspace(4, 30, 14)*SPC
    for tau in T0:
        for per in P0:
            r, q = _solve_osc(x, on, tau, per)
            if best is None or r < best[0]: best = (r, q, tau, per)
    for w in (.25, .1, .04):
        _, _, tau, per = best
        for a in (1-w, 1, 1+w):
            for b in (1-w/2, 1, 1+w/2):
                r, q = _solve_osc(x, on, tau*a, per*b)
                if r < best[0]: best = (r, q, tau*a, per*b)
    return best


def measure(x, spikes=True):
    x = np.asarray(x, float); x = _long_despike(x) if spikes else x; x = x-x.mean(); A = level(x); n = len(x)
    end = np.median(A[-3*SPC:]); lo = int(np.argmin(np.convolve(A, np.ones(SPC)/SPC, 'same')[SPC:-SPC]))+SPC
    if not A[lo] < 0.3: return None                        # 정전이 없다
    up = np.where(A[lo:] > 0.5*(A[lo]+min(end, 1)))[0]
    if not len(up): return None
    on = lo+int(up[0]); bad = np.where(np.abs(A[on:]-end) > BAND*end)[0]; read = int(bad[-1])+1 if len(bad) else 0
    # 돌아온 순간을 앞뒤 1주기 안에서 다시 찾는다: 앞은 거의 0, 뒤는 지수 회복
    C = np.r_[0, np.cumsum(x*x)]; best = None
    for step, ons in ((8, range(on-64, on+65, 8)), (1, None)):
        ons = ons or range(best[1]-7, best[1]+8)
        for o in ons:
            if o < SPC or o > n-3*SPC: continue
            for tau in (TAUS[::6] if step == 8 else [best[2]]):
                r, _ = _solve(x, o, tau); r += C[o]-C[lo]
                if best is None or r < best[0]: best = (r, o, tau)
    on = best[1]; R = [_solve(x, on, tau) for tau in TAUS]; k = int(np.argmin([r[0] for r in R])); q = R[k][1]
    f = q[0]+1j*q[1]; d = q[2]+1j*q[3]; t = np.arange(0, int(200*SPC)); amp = np.abs(f+d*np.exp(-t/TAUS[k]))/max(abs(f), 1e-6)
    o = _fit_osc(x, on); gain = (n-on)*np.log(R[k][0]/o[0]); osc = gain > GAIN; tau = TAUS[k]
    if osc:
        _, q, tau, per = o; f = q[0]+1j*q[1]; e = np.exp(-t/tau)
        amp = np.abs(f+e*((q[2]+1j*q[3])*np.cos(2*np.pi*t/per)+(q[4]+1j*q[5])*np.sin(2*np.pi*t/per)))/max(abs(f), 1e-6)
    b = np.where(np.abs(amp-1) > BAND)[0]; fit = int(b[-1])+1 if len(b) else 0
    return dict(on=on, read_ms=ms(read), fit_ms=ms(fit), tau_ms=ms(tau), gain=gain, osc=bool(osc), first=float(amp[0]*abs(f)), final=float(abs(f)), settled=on+fit < n-SPC, record_ms=ms(n-on))


def _long_despike(x):                                      # 구간 맞춤의 튀는 값 제거를 10주기씩 적용
    N = 640; y = x.copy()
    for a in range(0, len(x)-N+1, N): y[a:a+N] = _despike(x[a:a+N])
    return y
