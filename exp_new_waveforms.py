import sys; sys.path.insert(0,'.')
import numpy as np, pq_signal as P, adaptive_rule as AR, baseline, exp_mixed_snr as M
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
Xm,ym=M.train_set(M.TRAIN_RANGE,M.N_TRAIN,seed=20); rf=M.fit(Xm,ym)
for snr in (30,20):
    print('SNR',snr)
    for n,(kw,kind) in C.items():
        rng=np.random.default_rng(777); X=[];y=[]
        for lab in range(5):
            for _ in range(400):
                s=clean(lab,rng,**kw); X.append(s+noise(kind,np.sqrt((s**2).mean()/10**(snr/10)),rng)); y.append(lab)
        X=np.array(X);y=np.array(y);F=AR.extract7_all(X);A=[AR.extract_adaptive(s) for s in X]
        out=[]
        for nm,p in (('고정',baseline.predict(F)),('보정',np.array([AR.classify(a)[0] for a in A])),('RF혼합',rf.predict(F))):
            out.append(f"{nm} acc {np.mean(p==y):.3f} 오경보 {int((p[y==0]!=0).sum()):3d} 이벤트를정상 {int((p[y>0]==0).sum()):3d} 재현율 "+'/'.join(f'{np.mean(p[y==c]==c):.2f}' for c in range(5)))
        print(n,*out,sep='\n   ')
