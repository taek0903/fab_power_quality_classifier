"""강하 모양별 정확도와 안정 시간 측정 오차 그래프 (results/recovery_*.csv -> graphs/09_recovery/recovery.png)"""
import os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
have = {f.name for f in fm.fontManager.ttflist}
plt.rcParams['font.family'] = next((f for f in ('Malgun Gothic', 'Noto Sans KR', 'Noto Sans CJK KR', 'Noto Sans CJK JP', 'NanumGothic', 'AppleGothic') if f in have), 'sans-serif')
os.makedirs('graphs/09_recovery', exist_ok=True)
c = pd.read_csv('results/recovery_class.csv', encoding='utf-8-sig'); c = c[(c.잡음 == '저주파 잡음') & (c.SNR == 20)]; t = pd.read_csv('results/recovery_time.csv', encoding='utf-8-sig'); t = t[t.SNR == 20]
fig, ax = plt.subplots(1, 2, figsize=(15, 5.6)); S = ['네모 강하', '서서히 회복', '위상 변화', '두 단계 강하', '정전 후 회복']
for i, (m, k) in enumerate((('전환식(z=3)', '#8a8a8a'), ('구간 맞춤', '#257de0'), ('RF 구간특징', '#00a67e'))):
    b = ax[0].bar(np.arange(5)+(i-1)*.27, c[c.방식 == m].set_index('모양').loc[S, '정답률']*100, .25, color=k, label=m); ax[0].bar_label(b, fmt='%.0f', fontsize=10, padding=2)
ax[0].set_xticks(range(5), S); ax[0].set_ylim(0, 110); ax[0].set_ylabel('맞힌 비율 (%)'); ax[0].set_title('강하 모양별 정확도 (저주파 잡음 20dB)', loc='left', fontsize=12, pad=30)
L = [(m, n) for m in ('바로 회복', '서서히 회복', '출렁이며 회복') for n in ('고른 잡음', '저주파 잡음')]; q = t.set_index(['회복', '잡음'])
for i, (f, l, k) in enumerate((('곡선읽기_오차중앙값', '곡선에서 읽기', '#8a8a8a'), ('식맞춤_오차중앙값', '식 맞춤', '#257de0'))):
    v = [q.loc[a, f] for a in L]; b = ax[1].bar(np.arange(6)+(i-.5)*.38, v, .36, color=k, label=l); ax[1].bar_label(b, fmt='%.0f', fontsize=10, padding=2)
ax[1].set_xticks(range(6), [f'{a}\n{b}' for a, b in L]); ax[1].set_ylabel('안정 시간 오차의 중앙값 (ms)'); ax[1].set_ylim(0, 800); ax[1].set_title('정전 복구 후 안정 시간 측정 오차 (SNR 20dB)', loc='left', fontsize=12, pad=30)
for a in ax: a.legend(ncol=3, frameon=False, loc='lower left', bbox_to_anchor=(-.01, 1.0)); a.grid(axis='y', color='#e6e6e6'); a.set_axisbelow(True); a.spines[['top', 'right']].set_visible(False); a.tick_params(length=0)
fig.suptitle('강하 모양별 정확도와 안정 시간 측정', x=.01, ha='left', fontsize=15, fontweight='bold'); fig.text(.01, .9, '합성 파형. 왼쪽은 모양마다 600건 (난수 8001~8003), 오른쪽은 조건마다 300건 (난수 8201~8203)', color='#666', fontsize=10)
fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig('graphs/09_recovery/recovery.png', dpi=115)
