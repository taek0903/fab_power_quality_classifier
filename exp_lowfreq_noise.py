"""
저주파 잡음 구분 실험 — 고정 규칙 / 기존 보정 / 전환식 비교

구분 방법: 저주파 잡음 밀도와 고주파 잡음 밀도의 차이[dB]가 10dB를 넘으면 저주파 잡음으로 보고 보정 방법을 바꾼다.
  python exp_lowfreq_noise.py         합성 파형 7조건 x 난수 3개 (20dB)
  python exp_lowfreq_noise.py real    공개 실측 정상 파형 (data_real 폴더 필요)
실측 파형: Pierre Haessig, Grid voltage analysis, CC BY 4.0, https://github.com/pierre-haessig/grid-voltage
오경보 = 정상 400건 중 이상으로 판정한 건수. 10dB는 별도 난수(777)로 정했다.
"""
import pandas as pd
from scipy.signal import resample_poly
import sys; sys.path.insert(0,'.')
import numpy as np, pq_signal as P, adaptive_rule as AR
N,t,w=P.N,P.t,P.w
def clean(lab,rng,phase=False,df=0.,weak=False,bg=False):
    ww=2*np.pi*(60+(rng.uniform(-df,df) if df else 0)); ph=rng.uniform(0,2*np.pi) if phase else 0
    s=np.sin(ww*t+ph)
    if lab==4:
        if weak:                       # 전체 왜형률 6~9%
            a=rng.dirichlet([2,2,2])**.5*rng.uniform(.06,.09)
        else: a=rng.uniform(.05,.15,3)
        b=np.sqrt(1-(a**2).sum()); return b*s+sum(x*np.sin(k*(ww*t+ph)) for x,k in zip(a,(3,5,7)))
    A=1.
    if lab==0: A=rng.uniform(.98,1.02)
    else:
        t1,t2=P._window(rng,.5,9); m=P._mask(t1,t2)
        A={1:1-rng.uniform(.1,.9)*m,2:1+rng.uniform(.1,.8)*m,3:1-rng.uniform(.9,1)*m}[lab]
    if bg:                             # 배경 고조파 2~3% (기준 5% 아래 = 정상)
        s=s+rng.uniform(.02,.03)*np.sin(5*(ww*t+ph))
    return A*s
def noise(kind,sd,rng):
    if kind=='white': return rng.normal(0,sd,N)
    if kind=='pink':
        F=np.fft.rfft(rng.normal(0,1,N)); f=np.arange(len(F)); f[0]=1; x=np.fft.irfft(F/np.sqrt(f),N); return x/x.std()*sd
    x=np.zeros(N); k=rng.choice(N,13,replace=False); x[k]=rng.normal(0,1,13); return x/np.sqrt((x**2).mean())*sd  # 표본 2%만 튐
C={'0 기존 조건(새 난수)':({}, 'white'),'1 시작 위상 무작위':(dict(phase=True),'white'),'2 주파수 60±0.2Hz':(dict(phase=True,df=.2),'white'),
'3 배경 고조파 2~3%':(dict(phase=True,bg=True),'white'),'4 약한 고조파 6~9%':(dict(phase=True,weak=True),'white'),
'5 저주파에 몰린 잡음':(dict(phase=True),'pink'),'6 임펄스 잡음':(dict(phase=True),'impulse')}
def band_db(sig):
    """저주파 잡음 밀도 - 고주파 잡음 밀도 [dB]. 저주파=주기별 직류칸, 고주파=16~31차. 백색이면 0 근처"""
    Y=AR.cycle_spectra(sig); lo=np.median(Y[:,0]**2)/0.455; hi=np.median(np.mean(Y[:,16:32]**2,axis=1))
    return 10*np.log10(max(lo,1e-15)/max(hi,1e-15))
def extract_v2(sig,window=32):
    # (1) 한 주기 평균을 빼 느린 흔들림 제거 (2) 신호가 없는 짝수차 칸으로 2~15차 잡음을 직접 추정
    k=np.ones(64)/64; v=np.convolve(sig,k,'valid'); m=np.r_[np.full(32,v[0]),v,np.full(len(sig)-32-len(v),v[-1])]
    s=sig-m; Y=AR.cycle_spectra(s)**2
    ev=np.median(Y[:,2:17:2],axis=0)/np.log(2)          # 지수분포 중앙값 → 평균
    c=np.polyfit(np.log(np.arange(2,17,2)),np.log(np.maximum(ev,1e-15)),1)
    pk=np.exp(np.polyval(c,np.log(np.arange(1,32)))); s2=pk.sum()/2; sg=np.sqrt(s2)
    r2=AR.moving_rms(s,window)**2; rc=np.sqrt(np.maximum(r2-2*s2,0))
    sd=np.sqrt(pk[0]*2/2+(s2+s2**2)/window)             # 기본파 근처 잡음이 실효값을 직접 흔드는 몫 추가
    f=np.sqrt(Y[:,1]); ok=f>1e-6; h=Y[:,2:16].sum(1)
    th=float(np.median(np.sqrt(np.maximum(h[ok]-pk[1:15].sum(),0))/f[ok])) if ok.any() else 0.
    return dict(rms_min_c=rc.min(),rms_max_c=rc.max(),thd_c=th,rms_sd=sd,thd=th,rms_min=0,rms_max=0)
def data(name,snr,seed,n=400):
    kw,kind=C[name]; rng=np.random.default_rng(seed);X=[];y=[]
    for lab in range(5):
        for _ in range(n):
            s=clean(lab,rng,**kw);X.append(s+noise(kind,np.sqrt((s**2).mean()/10**(snr/10)),rng));y.append(lab)
    return np.array(X),np.array(y)
SW=10.
def judge(s): 
    d=band_db(s); return AR.classify(extract_v2(s) if d>SW else AR.extract_adaptive(s))[0]
def ev(X,y):
    p1=np.array([AR.classify(AR.extract_adaptive(s))[0] for s in X]); p2=np.array([judge(s) for s in X])
    f=np.array([AR.classify(AR.extract_adaptive(s),'fixed')[0] for s in X])
    r=[]
    for p in(f,p1,p2): r+= [(p==y).mean(),(p[y==0]!=0).sum(),(p[y>0]==0).sum()]
    return r+[np.mean([band_db(s)>SW for s in X])]
mode=sys.argv[1] if len(sys.argv)>1 else 'syn'
if mode=='syn':
    for n in C:
        R=np.array([ev(*data(n,20,sd,400)) for sd in (1001,1002,1003)])
        print(n); 
        for i,k in enumerate(('고정','보정v1','전환식')): a=R[:,3*i:3*i+3]; print('   %s 정확도 %.3f~%.3f 오경보 %d~%d 이벤트를정상(/1600) %d~%d'%(k,a[:,0].min(),a[:,0].max(),a[:,1].min(),a[:,1].max(),a[:,2].min(),a[:,2].max()))
        print('   저주파 판정 비율 %.3f'%R[:,9].mean())
else:
    base=[]
    for f in ('3ph_2025-10-08','2025-10-20','2025-12-02'):
        d=pd.read_csv(f'data_real/Grid_volt_{f}.csv',skiprows=2)
        for c in d.columns[1:]:
            v=d[c].to_numpy(); x=resample_poly(v,4,125); tt=np.arange(len(v))/1e5
            best=None
            for fr in np.arange(49.8,50.21,.02):
                M_=np.column_stack([g(2*np.pi*k*fr*tt) for k in range(1,16) for g in(np.sin,np.cos)]+[np.ones(len(v))]); q,res,*_=np.linalg.lstsq(M_,v,rcond=None); e=((v-M_@q)**2).mean()
                if best is None or e<best[0]: best=(e,fr,q)
            e,fr,q=best; A=np.hypot(q[0],q[1]); s=x/A; a=AR.extract_adaptive(s)
            print(f,c,'샘플',len(s),'주파수%.2f'%fr,'THD %.4f 보정THD %.4f'%(a['thd'],a['thd_c']),'추정SNR %.1f'%a['snr_est'],'잔차SNR %.1f'%(10*np.log10((v**2).mean()/e)),'rms %.3f~%.3f'%(a['rms_min'],a['rms_max']),'고정/보정/전환',AR.classify(a,'fixed')[0],AR.classify(a)[0],judge(s))
            h=(q[0:30:2]+1j*q[1:30:2])/A; base.append(h)
    print('실측 고조파를 넣은 파형 (정상 400 + 이벤트 3종 각 400)')
    for snr in (30,20):
      for kind in('white','pink','impulse'):
        rng=np.random.default_rng(2001);X=[];y=[]
        for lab in range(4):
            for i in range(400):
                h=base[i%len(base)]; w0=2*np.pi*60; s=sum((abs(z)*np.sin((k+1)*w0*t+np.angle(z)))for k,z in enumerate(h))
                if lab:
                    t1,t2=P._window(rng,.5,9);m=P._mask(t1,t2); s=s*{1:1-rng.uniform(.1,.9)*m,2:1+rng.uniform(.1,.8)*m,3:1-rng.uniform(.9,1)*m}[lab]
                X.append(s+noise(kind,np.sqrt((s**2).mean()/10**(snr/10)),rng));y.append(lab)
        r=ev(np.array(X),np.array(y)); print(snr,kind,'고정 %.3f/%d  보정 %.3f/%d  전환 %.3f/%d 이벤트를정상 %d'%(r[0],r[1],r[3],r[4],r[6],r[7],r[8]))
