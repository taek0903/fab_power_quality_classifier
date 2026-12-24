"""python exp_zenodo.py   (data/PDQ_10c_Clasiffy_data.csv 필요, 약 20초)

Zenodo 22816322 (Yuan & Wang 2026, CC BY 4.0) 실험장비 계측 파형으로 기준을 고치지 않고 판정.
1024점(10주기) → 640점(한 주기 64점)으로 재표본화. 진폭은 그대로 (정상 파형 피크 1 = 1 pu).
번호 0~5 의미는 Zenodo 설명 순서와 특징으로 추정한 것 (원문에 번호 표가 없음).
번호 6~9(복합 이벤트)는 설명 순서와 특징이 맞지 않아 번호를 정하지 않고 판정 분포만 본다.
판정 기준은 고치지 않았다."""
import sys; sys.path.insert(0,'.')
import numpy as np
from scipy.signal import resample_poly
import adaptive_rule as AR, baseline, exp_mixed_snr as M
src=open('exp_lowfreq_noise.py',encoding='utf-8').read().split("mode=sys.argv")[0]
g={}; exec(src,g); judge=g['judge']; noise=g['noise']
import pandas as pd
d=pd.read_csv('data/PDQ_10c_Clasiffy_data.csv').to_numpy(np.float64)   # 마지막 열 = 번호
X=d[:,:-1]; y=d[:,-1].astype(int)
X=resample_poly(X,5,8,axis=1); assert X.shape[1]==640
MAP={0:0,1:2,2:1,3:4,5:3}            # Zenodo 번호 → 우리 번호 (추정)
KO=['정상','강하','상승','정전','고조파']
Xm,ym=M.train_set(M.TRAIN_RANGE,M.N_TRAIN,seed=20); rf=M.fit(Xm,ym)
def run(Xs,tag):
    F=AR.extract7_all(Xs)
    P={'고정':baseline.predict(F),
       '보정':np.array([AR.classify(AR.extract_adaptive(s))[0] for s in Xs]),
       '전환식':np.array([judge(s) for s in Xs]),
       'RF혼합':rf.predict(F)}
    snr=np.array([AR.extract_adaptive(s)['snr_est'] for s in Xs])
    print(f'\n== {tag}  (추정 SNR 중앙값: 번호별 '+' '.join(f'{c}:{np.median(snr[y==c]):.0f}' for c in range(10))+' dB)')
    inn=np.isin(y,list(MAP)); yt=np.array([MAP.get(c,-1) for c in y])
    for k,p in P.items():
        acc=(p[inn]==yt[inn]).mean(); fa=int((p[y==0]!=0).sum()); miss=int((p[inn&(yt>0)]==0).sum())
        rec='/'.join(f'{KO[MAP[c]]} {np.mean(p[y==c]==MAP[c]):.2f}' for c in (0,2,1,5,3))
        print(f'  {k:5s} 5종 정확도 {acc:.3f} | 오경보 {fa}/500 | 이벤트를 정상 {miss}/2000 | {rec}')
    for c in (4,6,7,8,9):
        print(f'  번호 {c} 판정 분포 ', '  '.join(f"{k}: "+','.join(f'{KO[j]}{np.sum(p[y==c]==j)}' for j in range(5) if np.sum(p[y==c]==j)) for k,p in P.items()))
    return P
P=run(X,'원본 그대로')
rng=np.random.default_rng(3001)
# 참고: 같은 파형에 20dB 잡음을 더한 경우 (원본 판정과 섞지 않는다)
rng=np.random.default_rng(3001)
for kind in ('white','pink'):
    Xn=np.array([s+noise(kind,np.sqrt((s**2).mean()/10**2),rng) for s in X])
    run(Xn,f'20dB {kind} 잡음 추가 (참고)')
