"""최저 전압 보정 그래프 (results/depth.csv -> graphs/10_depth/depth.png)"""
import os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
have = {f.name for f in fm.fontManager.ttflist}
plt.rcParams['font.family'] = next((f for f in ('Malgun Gothic', 'Noto Sans KR', 'Noto Sans CJK KR', 'Noto Sans CJK JP', 'NanumGothic', 'AppleGothic') if f in have), 'sans-serif')
os.makedirs('graphs/10_depth', exist_ok=True)
d = pd.read_csv('results/depth.csv', encoding='utf-8-sig'); d = d[(d.잡음 == '저주파 잡음') & (d.SNR == 20)]; S = ['네모 강하', '위상 변화', '서서히 회복', '두 단계 강하']
fig, ax = plt.subplots(1, 2, figsize=(14, 5.4))
for a, f, k, fmt in ((ax[0], '절대오차중앙값', 1, '%.3f'), (ax[1], '판단_05pu', 100, '%.0f')):
    for i, (m, c) in enumerate((('실효값 최소', '#8a8a8a'), ('구간 맞춤', '#f47230'), ('이번 보정', '#257de0'))):
        b = a.bar(np.arange(4)+(i-1)*.27, d[d.방식 == m].set_index('모양').loc[S, f]*k, .25, color=c, label={'이번 보정': '구간 맞춤 + 최저 전압 보정'}.get(m, m)); a.bar_label(b, fmt=fmt, fontsize=9.5, padding=2)
    a.set_xticks(range(4), S); a.legend(ncol=3, frameon=False, loc='lower left', bbox_to_anchor=(-.01, 1.0), fontsize=9.5, columnspacing=1.2); a.grid(axis='y', color='#e6e6e6'); a.set_axisbelow(True); a.spines[['top', 'right']].set_visible(False); a.tick_params(length=0)
ax[0].set_ylabel('최저 전압 오차의 중앙값 (pu)'); ax[0].set_ylim(0, .085); ax[0].set_title('최저 전압 측정 오차', loc='left', fontsize=12, pad=30)
ax[1].set_ylabel('맞힌 비율 (%)'); ax[1].set_ylim(0, 112); ax[1].set_title('0.5pu 미만 여부 판단 정확도', loc='left', fontsize=12, pad=30)
fig.suptitle('최저 전압 보정 전후 비교', x=.01, ha='left', fontsize=15, fontweight='bold'); fig.text(.01, .9, '합성 파형, 저주파 잡음 20dB, 모양마다 600건 (난수 9001~9003)', color='#666', fontsize=10)
fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig('graphs/10_depth/depth.png', dpi=115)
