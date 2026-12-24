"""
저주파 보정의 여유 폭(보호대 = z x 실효값 흔들림) 크기 실험
  - 저주파 잡음으로 판정된 파형(dB 차이 > 10)에만 z를 바꾼다. 기존 보정의 z=3은 그대로 둔다.
  - z는 난수 777로 정하고(정확도 최대), 한 번도 쓰지 않은 난수 3001~3003으로 시험한다.
  python exp_guard_width.py
"""
import sys; sys.path.insert(0,'.')
import numpy as np, adaptive_rule as AR
G={}; exec(open('exp_lowfreq_noise.py',encoding='utf-8').read().split("mode=sys.argv")[0],G)
KO=['정상','강하','상승','정전','고조파']
def load(name,snr,seed):
    X,y=G['data'](name,snr,seed); low=[G['band_db'](s)>G['SW'] for s in X]
    return [(G['extract_v2'](s) if l else AR.extract_adaptive(s),l) for s,l in zip(X,low)],y
def score(D,z):
    A,y=D; p=np.array([AR.classify(a,'adaptive',z if l else 3.0)[0] for a,l in A])
    return [(p[y==0]!=0).sum(),(p[y>0]==0).sum(),(p==y).mean()]+[(p[y==c]==c).mean() for c in range(5)]
P='5 저주파에 몰린 잡음'; ZS=[0,.5,.75,1,1.25,1.5,2,2.5,3]
print('[1] z 정하기 - 난수 777, 저주파 잡음 20dB'); D=load(P,20,777); R=[score(D,z) for z in ZS]
for z,r in zip(ZS,R): print('  z=%-4g 오경보 %3d/400  미검출 %3d/1600  정확도 %.3f'%(z,*r[:3]))
Z=ZS[int(np.argmax([r[2] for r in R]))]; print('  → 고른 z =',Z)
def line(name,snr,seeds):
    DS=[load(name,snr,s) for s in seeds]
    for z in (3.0,Z):
        r=np.array([score(D,z) for D in DS]); a,b=r.min(0),r.max(0)
        print('   z=%-4g 오경보 %d~%d/400  미검출 %d~%d/1600  정확도 %.3f~%.3f  | '%(z,a[0],b[0],a[1],b[1],a[2],b[2])+' '.join('%s %.2f'%(KO[c],r[:,3+c].mean()) for c in range(5)))
print('[2] 시험 - 새 난수 3001~3003')
for snr in (30,20,15): print('  저주파 잡음 %ddB'%snr); line(P,snr,(3001,3002,3003))
print('[3] 다른 조건 20dB, 새 난수 3001~3003')
for n in G['C']:
    if n!=P: print(' ',n); line(n,20,(3001,3002,3003))
