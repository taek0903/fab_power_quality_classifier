"""넓은 잡음 범위 시험 그래프 (results/wide_noise.csv -> graphs/07_wide_noise/)"""
import os, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
have = {f.name for f in fm.fontManager.ttflist}
plt.rcParams['font.family'] = next((f for f in ('Malgun Gothic', 'Noto Sans KR', 'Noto Sans CJK KR', 'Noto Sans CJK JP', 'NanumGothic', 'AppleGothic') if f in have), 'sans-serif')
plt.rcParams['axes.unicode_minus'] = False
os.makedirs('graphs/07_wide_noise', exist_ok=True)
d = pd.read_csv('results/wide_noise.csv', encoding='utf-8-sig'); d = d[d.조건 == '범위']
S = {'전환식(z=3)': '#8a8a8a', '전환식(z=0.75)': '#f47230', '구간 맞춤': '#257de0', 'RF 구간특징': '#00a67e'}
fig, ax = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey='row')
for j, n in enumerate(('고른 잡음', '저주파 잡음', '튀는 잡음')):
    for m, c in S.items():
        q = d[(d.잡음 == n) & (d.방식 == m)].sort_values('SNR')
        ax[0, j].plot(q.SNR, q.정확도*100, 'o-', color=c, lw=2, ms=5, label=m)
        ax[1, j].plot(q.SNR, (1-q.정상정확도)*100, 'o-', color=c, lw=2, ms=5)
    ax[0, j].set_title(n, loc='left', fontsize=12); ax[1, j].set_xlabel('SNR (dB), 오른쪽일수록 잡음이 큼')
ax[0, 0].set_ylabel('5종 정확도 (%)'); ax[1, 0].set_ylabel('오경보율 (%)'); ax[0, 0].invert_xaxis(); ax[0, 0].set_xticks([30, 20, 15, 12, 10])
for a in ax.ravel(): a.grid(axis='y', color='#e6e6e6'); a.spines[['top', 'right']].set_visible(False); a.tick_params(length=0)
fig.suptitle('잡음 크기에 따른 정확도와 오경보율', x=.01, ha='left', fontsize=15, fontweight='bold')
fig.text(.01, .925, '합성 파형 유형당 400건씩 3회 평균 (난수 4001~4003). 고른 잡음과 튀는 잡음에서는 두 전환식의 선이 겹침', color='#666', fontsize=10)
fig.legend(*ax[0, 0].get_legend_handles_labels(), ncol=4, frameon=False, loc='upper left', bbox_to_anchor=(.0, .92)); fig.tight_layout(rect=(0, 0, 1, .89))
fig.savefig('graphs/07_wide_noise/accuracy_false_alarm.png', dpi=130)
