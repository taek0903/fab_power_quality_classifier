"""
2026.12.24 추가 실험 그림과 표 만들기 (README '추가 실험' 절)

  python plot_noise_experiments.py        약 1~2분

만드는 것
  graphs/06_noise_type/false_alarm_by_noise.png   잡음 종류별 오경보 비율
  graphs/06_noise_type/confusion_lowfreq.png      저주파 잡음 20dB 혼동행렬
  graphs/06_noise_type/guard_width.png            여유 폭 배수 z에 따른 오경보와 미검출
  graphs/06_noise_type/rms_shape.png              실효값 곡선의 모양 (정상+잡음 / 플리커 / 강하)
  graphs/06_noise_type/flicker_tradeoff.png       dB만 볼 때와 모양까지 볼 때의 득실
  results/noise_type_false_alarm.csv, noise_type_confusion.csv, guard_width_sweep.csv, flicker_tradeoff.csv

숫자를 손으로 적지 않고 실험 코드로 다시 계산해서 그린다.
"""
import contextlib, io, os, sys
sys.path.insert(0, '.')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import adaptive_rule as AR, exp_mixed_snr as M, exp_shape_switch as E

G = {}; exec(open('exp_lowfreq_noise.py', encoding='utf-8').read().split("mode=sys.argv")[0], G)
OUT = 'graphs/06_noise_type'
KO = ['정상', '강하', '상승', '정전', '고조파']
WHITE, PINK, IMP = '1 시작 위상 무작위', '5 저주파에 몰린 잡음', '6 임펄스 잡음'
INK, SUB, GRID = '#191919', '#666666', '#e6e6e6'
GRAY, ORANGE, BLUE, AQUA, VIOLET = '#8a8a8a', '#f47230', '#257de0', '#00b894', '#6a4ce2'

have = {f.name for f in font_manager.fontManager.ttflist}
for name in ('Malgun Gothic', 'AppleGothic', 'NanumGothic', 'Noto Sans CJK KR', 'Noto Sans CJK JP'):
    if name in have: plt.rcParams['font.family'] = name; break
plt.rcParams.update({'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bdbdbd', 'text.color': INK, 'axes.labelcolor': SUB,
                     'xtick.color': SUB, 'ytick.color': SUB, 'font.size': 11})

def head(fig, title, sub):
    fig.text(0.012, 0.975, title, fontsize=14, fontweight='bold', va='top')
    fig.text(0.012, 0.905, sub, fontsize=10, color=SUB, va='top')

def save(fig, name):
    fig.savefig(f'{OUT}/{name}', dpi=130, facecolor='white'); plt.close(fig); print('저장', f'{OUT}/{name}')

# ── 판정 ───────────────────────────────────────────
def feats(name, snr, seed):
    """(특징, 저주파 판정 여부) 목록과 정답. 특징은 전환식이 고른 보정의 것"""
    X, y = G['data'](name, snr, seed); low = [G['band_db'](s) > G['SW'] for s in X]
    return [(G['extract_v2'](s) if l else AR.extract_adaptive(s), l) for s, l in zip(X, low)], y, X

def switch(A, z): return np.array([AR.classify(a, 'adaptive', z if l else 3.0)[0] for a, l in A])

# ── 1. 잡음 종류별 오경보 ───────────────────────────
def fig_false_alarm(rf):
    rows = []
    for nm, name in (('고르게 퍼진 잡음', WHITE), ('저주파에 몰린 잡음', PINK), ('순간적으로 튀는 잡음', IMP)):
        for sd in (1001, 1002, 1003):
            A, y, X = feats(name, 20, sd); n = y == 0
            B = [AR.extract_adaptive(s) for s in X[n]]
            P = {'고정 규칙': [AR.classify(a, 'fixed')[0] for a in B], '학습 모델 (RF 혼합 학습)': rf.predict(AR.extract7_all(X[n])),
                 '잡음 보정': [AR.classify(a)[0] for a in B], '전환식 (z=3)': switch(A, 3.0)[n]}
            rows += [dict(잡음=nm, 난수=sd, 방식=k, 오경보=int((np.array(p) != 0).sum()), 정상=400) for k, p in P.items()]
    t = pd.DataFrame(rows); t.to_csv('results/noise_type_false_alarm.csv', index=False, encoding='utf-8-sig')
    m = t.groupby(['잡음', '방식'], sort=False).오경보.mean().unstack() / 4
    fig, ax = plt.subplots(figsize=(9.6, 4.9)); fig.subplots_adjust(left=.07, right=.985, top=.76, bottom=.09)
    w = .19
    for i, (k, c) in enumerate(zip(m.columns, (GRAY, ORANGE, BLUE, AQUA))):
        x = np.arange(3) + (i - 1.5) * (w + .015); ax.bar(x, m[k], w, color=c, label=k, zorder=2)
        for a, v in zip(x, m[k]): ax.text(a, v + 1.5, '0' if v == 0 else (f'{v:.1f}' if v < 10 else f'{v:.0f}'), ha='center', fontsize=10)
    ax.set_xticks(range(3), m.index, fontsize=11.5, color=INK); ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel('오경보 비율 (%)'); ax.grid(axis='y', color=GRID, zorder=0); ax.tick_params(length=0)
    ax.legend(ncol=4, frameon=False, loc='lower left', bbox_to_anchor=(-.01, 1.0), fontsize=10.5, handlelength=1, columnspacing=1.6)
    head(fig, '잡음 종류별 오경보 비율 (SNR 20dB)', '정상 파형을 이상으로 판정한 비율, 합성 파형 400건씩 3회 평균 (난수 1001~1003)')
    save(fig, 'false_alarm_by_noise.png'); print(t.groupby(['잡음', '방식'], sort=False).오경보.agg(['min', 'max']).to_string())

# ── 2. 저주파 잡음 혼동행렬 ─────────────────────────
def fig_confusion(D):
    y = np.concatenate([d[1] for d in D])
    P = {'잡음 보정': np.concatenate([[AR.classify(AR.extract_adaptive(s))[0] for s in d[2]] for d in D]),
         '전환식 (z=3)': np.concatenate([switch(d[0], 3.0) for d in D]),
         '전환식 + 여유 폭 축소 (z=0.75)': np.concatenate([switch(d[0], .75) for d in D])}
    cm = LinearSegmentedColormap.from_list('b', ['#ffffff', '#cce3fd', '#6aabf1', '#257de0', '#0e3d7e'])
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 5.3), sharey=True); fig.subplots_adjust(left=.06, right=.99, top=.77, bottom=.11, wspace=.07)
    rows = []
    for ax, (k, p) in zip(axs, P.items()):
        C = np.array([[(p[y == a] == b).sum() for b in range(5)] for a in range(5)]); R = C / C.sum(1, keepdims=True) * 100
        rows += [dict(방식=k, 실제=KO[a], 판정=KO[b], 건수=int(C[a, b])) for a in range(5) for b in range(5)]
        ax.imshow(R, cmap=cm, vmin=0, vmax=100)
        for a in range(5):
            for b in range(5):
                if C[a, b]: ax.text(b, a, '<1%' if R[a, b] < 1 else '>99%' if 99.5 <= R[a, b] < 100 else f'{R[a,b]:.0f}%', ha='center', va='center', fontsize=11.5,
                                    color='white' if R[a, b] > 55 else INK, fontweight='bold' if a == b else 'normal')
        ax.set_xticks(range(5), KO); ax.set_yticks(range(5), KO); ax.tick_params(length=0, labelsize=11)
        ax.set_xticks(np.arange(-.5, 5), minor=True); ax.set_yticks(np.arange(-.5, 5), minor=True); ax.grid(which='minor', color='#e0e0e0', lw=1)
        ax.tick_params(which='minor', length=0); [s.set_visible(False) for s in ax.spines.values()]
        ax.set_title(f'{k}\n정확도 {np.mean(p == y):.3f}', fontsize=12, loc='left', color=INK); ax.set_xlabel('판정')
    axs[0].set_ylabel('실제')
    head(fig, '판정 방식별 혼동행렬 (저주파 잡음 20dB)', '실제 유형별 비율(행 합계 100%), 합성 파형 유형당 1,200건 (난수 3001~3003), 빈칸은 0건')
    pd.DataFrame(rows).to_csv('results/noise_type_confusion.csv', index=False, encoding='utf-8-sig'); save(fig, 'confusion_lowfreq.png')

# ── 3. 여유 폭 ──────────────────────────────────────
def fig_guard(D20, D15):
    Z = [0, .25, .5, .75, 1, 1.25, 1.5, 2, 2.5, 3, 3.5, 4]; rows = []
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.9), sharey=True); fig.subplots_adjust(left=.065, right=.985, top=.74, bottom=.13, wspace=.08)
    for ax, snr, D in ((axs[0], 20, D20), (axs[1], 15, D15)):
        y = np.concatenate([d[1] for d in D]); fa, ms = [], []
        for z in Z:
            p = np.concatenate([switch(d[0], z) for d in D]); fa.append(np.mean(p[y == 0] != 0) * 100); ms.append(np.mean(p[y > 0] == 0) * 100)
            rows.append(dict(SNR=snr, z=z, 오경보율=round(fa[-1], 2), 미검출률=round(ms[-1], 2), 정확도=round(np.mean(p == y), 4)))
        ax.plot(Z, fa, color=VIOLET, lw=2, label='오경보 (정상을 이상으로 판정)'); ax.plot(Z, ms, color=ORANGE, lw=2, label='미검출 (이벤트를 정상으로 판정)')
        for z, tag in ((.75, 'z=0.75'), (3, 'z=3 (기본값)')):
            i = Z.index(z); ax.axvline(z, color='#c4c4c4', lw=1, ls=(0, (3, 3)), zorder=0); ax.text(z + .05, 97, tag, fontsize=10, color=SUB, va='top')
            for v, c in ((fa[i], VIOLET), (ms[i], ORANGE)): ax.plot(z, v, 'o', ms=8, color=c, mec='white', mew=1.5, zorder=3)
            top, low = ((fa[i], '오경보'), (ms[i], '미검출')) if fa[i] >= ms[i] else ((ms[i], '미검출'), (fa[i], '오경보'))
            if top[0] - low[0] > 5:
                left = z == 3       # 오른쪽으로 올라가는 미검출 선을 피해 왼쪽에 적는다
                ax.text(z - .08 if left else z + .12, top[0] + 3, f'{top[1]} {top[0]:.1f}%', fontsize=10.5, ha='right' if left else 'left')
                ax.text(z + .08 if left else z - .08, low[0] + 2, f'{low[1]} {low[0]:.1f}%', fontsize=10.5, ha='left' if left else 'right')
            else:
                ax.text(z + .08, 14, f'오경보 {fa[i]:.1f}%\n미검출 {ms[i]:.1f}%', fontsize=10.5, va='bottom')
        ax.set_title(f'저주파 잡음 {snr}dB', loc='left', fontsize=12); ax.set_xlabel('여유 폭 배수 z  (왼쪽: 좁음, 오른쪽: 넓음)')
        ax.set_xlim(-.05, 4.05); ax.set_ylim(0, 100); ax.grid(axis='y', color=GRID); ax.tick_params(length=0)
    axs[0].set_ylabel('비율 (%)'); h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, frameon=False, loc='upper left', bbox_to_anchor=(.005, .87), fontsize=10.5)
    head(fig, '여유 폭 배수 z에 따른 오경보율과 미검출률', '저주파 보정에만 적용, z=0.75는 난수 777로 선정, 그래프는 난수 3001~3003 결과')
    pd.DataFrame(rows).to_csv('results/guard_width_sweep.csv', index=False, encoding='utf-8-sig'); save(fig, 'guard_width.png')

# ── 4. 실효값 곡선 모양 ─────────────────────────────
def fig_shape():
    X, y = E.make('pink', 20, 1001); t = (np.arange(E.L) + E.SPC / 2) / 3840 * 1000
    r2 = np.array([E.shape_fit(s)[0] for s in X])
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.2), sharey=True); fig.subplots_adjust(left=.06, right=.99, top=.70, bottom=.14, wspace=.07)
    for ax, lab, nm, c in ((axs[0], 0, '정상 + 저주파 잡음', GRAY), (axs[1], 5, '플리커 + 저주파 잡음', BLUE), (axs[2], 1, '순시전압강하 + 저주파 잡음', ORANGE)):
        i = np.where(y == lab)[0]; med = np.median(r2[i])
        if lab == 1:      # 강하는 구형파 틀을 통과한 것 가운데 대표
            i = i[r2[i] >= E.TH_R2]; med = np.median(r2[i])
        k = i[np.argmin(abs(r2[i] - med))]
        d = E.envelope(X[k]); u = d - d.mean(); b = E._B[int(np.argmax((E._B @ u) ** 2))]; fit = d.mean() + (b @ u) * b
        ax.plot(t, d, color=c, lw=2, label='실효값'); ax.plot(t, fit, color=INK, lw=1.3, ls=(0, (4, 3)), label='가장 잘 맞는 틀')
        ax.set_title(f'{nm}\nR² {r2[k]:.2f} ({E.shape_fit(X[k])[1]} 틀) → ' + ('신호 판정' if r2[k] >= E.TH_R2 else '잡음 판정'), loc='left', fontsize=11.5)
        ax.set_xlabel('시간 (ms)'); ax.grid(axis='y', color=GRID); ax.tick_params(length=0)
    axs[0].set_ylabel('실효값 (pu)'); axs[0].set_ylim(0, 1.35)
    h = [plt.Line2D([], [], color=SUB, lw=2.5), plt.Line2D([], [], color=INK, lw=1.3, ls=(0, (4, 3)))]
    axs[0].legend(h, ['실효값 (색 실선)', '가장 잘 맞는 틀 (점선)'], frameon=False, fontsize=10, loc='lower left')
    head(fig, '실효값 곡선 모양 비교: 정상, 플리커, 순시전압강하', f'저주파 잡음 20dB, R² {E.TH_R2:.2f} 이상은 신호, 미만은 잡음으로 판정')
    save(fig, 'rms_shape.png')

# ── 5. dB만 / dB+모양 ───────────────────────────────
def fig_flicker():
    rows = []
    for sd in (1001, 1002, 1003):
        X, y = E.make('pink', 20, sd)
        for k in ('전환식(dB)', '전환식(dB+모양)'):
            p = np.array([E.methods()[k](s) for s in X])
            rows.append(dict(난수=sd, 방식=k, 플리커를_이상으로=np.mean(p[y == 5] != 0) * 100, 상승_정확도=np.mean(p[y == 2] == 2) * 100, 강하_정확도=np.mean(p[y == 1] == 1) * 100))
    t = pd.DataFrame(rows).round(2); t.to_csv('results/flicker_tradeoff.csv', index=False, encoding='utf-8-sig'); m = t.groupby('방식', sort=False).mean(); print(t.to_string())
    fig, ax = plt.subplots(figsize=(8.6, 4.3)); fig.subplots_adjust(left=.085, right=.985, top=.73, bottom=.09); w = .26
    for i, (k, c) in enumerate(zip(m.index, (AQUA, BLUE))):
        v = m.loc[k, ['플리커를_이상으로', '강하_정확도', '상승_정확도']].to_numpy(); x = np.arange(3) + (i - .5) * (w + .02)
        ax.bar(x, v, w, color=c, label=('dB 차이만 사용', 'dB 차이 + 모양')[i], zorder=2)
        for a, b in zip(x, v): ax.text(a, b + 1.5, f'{b:.0f}%', ha='center', fontsize=10.5)
    ax.set_xticks(range(3), ['플리커를 이상으로 판정', '순시전압강하 정확도', '순시전압상승 정확도'], color=INK)
    ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 25)); ax.set_ylabel('비율 (%)'); ax.grid(axis='y', color=GRID, zorder=0); ax.tick_params(length=0)
    ax.legend(ncol=2, frameon=False, loc='lower left', bbox_to_anchor=(-.01, 1.0), handlelength=1)
    head(fig, '모양 판정 추가 전후 비교 (저주파 잡음 20dB)', '합성 파형 유형당 400건씩 3회 평균 (난수 1001~1003, z=3), 높을수록 좋음')
    save(fig, 'flicker_tradeoff.png')

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()): E.calibrate()
    Xm, ym = M.train_set(M.TRAIN_RANGE, M.N_TRAIN, seed=20)
    fig_false_alarm(M.fit(Xm, ym))
    D20 = [feats(PINK, 20, s) for s in (3001, 3002, 3003)]; D15 = [feats(PINK, 15, s) for s in (3001, 3002, 3003)]
    fig_confusion(D20); fig_guard(D20, D15); fig_shape(); fig_flicker()
