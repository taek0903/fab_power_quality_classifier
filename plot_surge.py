"""서지 구분 그래프 (results/surge.csv, surge_size.csv -> graphs/08_surge/surge.png)"""
import os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
have = {f.name for f in fm.fontManager.ttflist}
plt.rcParams['font.family'] = next((f for f in ('Malgun Gothic', 'Noto Sans KR', 'Noto Sans CJK KR', 'Noto Sans CJK JP', 'NanumGothic', 'AppleGothic') if f in have), 'sans-serif')
os.makedirs('graphs/08_surge', exist_ok=True)
d = pd.read_csv('results/surge.csv', encoding='utf-8-sig'); d = d[d.SNR == 20]; q = pd.read_csv('results/surge_size.csv', encoding='utf-8-sig')
fig, ax = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw=dict(width_ratios=[1.5, 1])); x = np.arange(len(d))
for i, (c, l, k) in enumerate((('서지를정상으로_전환식', '전환식', '#8a8a8a'), ('서지를정상으로_구간맞춤', '구간 맞춤', '#f47230'), ('서지를정상으로_이번', '구간 맞춤 + 서지 구분', '#257de0'))):
    b = ax[0].bar(x+(i-1)*.27, d[c]*100, .25, color=k, label=l); ax[0].bar_label(b, fmt='%.0f', fontsize=10, padding=2)
ax[0].set_xticks(x, d.잡음); ax[0].set_ylim(0, 100); ax[0].set_ylabel('서지를 정상으로 판정한 비율 (%)'); ax[0].set_title('서지 미검출률 (SNR 20dB)', loc='left', fontsize=12, pad=30)
ax[0].legend(ncol=3, frameon=False, loc='lower left', bbox_to_anchor=(-.01, 1.0)); ax[0].grid(axis='y', color='#e6e6e6'); ax[0].set_axisbelow(True); ax[0].spines[['top', 'right']].set_visible(False)
t = q.pivot(index='꼭대기', columns='시정수', values='검출률')*100; ax[1].imshow(t.values, cmap='Blues', vmin=0, vmax=110, aspect='auto')
for i in range(t.shape[0]):
    for j in range(t.shape[1]): v = t.values[i, j]; ax[1].text(j, i, f'{v:.0f}%', ha='center', va='center', fontsize=12, color='white' if v > 60 else '#222')
ax[1].set_xticks(range(t.shape[1]), t.columns); ax[1].set_yticks(range(t.shape[0]), t.index); ax[1].set_xlabel('서지 길이 (시정수)'); ax[1].set_ylabel('서지 꼭대기 크기'); ax[1].tick_params(length=0)
ax[1].spines[:].set_visible(False); ax[1].set_title('크기와 길이별 서지 검출률 (모든 조건 합산)', loc='left', fontsize=12, pad=30)
fig.suptitle('서지 구분 전후 비교', x=.01, ha='left', fontsize=15, fontweight='bold'); fig.text(.01, .9, '합성 파형, 조건마다 서지 600건 (난수 7001~7003)', color='#666', fontsize=10)
fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig('graphs/08_surge/surge.png', dpi=120)
