"""OscGrid 읽기 시험. 실제 자료 대신 같은 형식의 모의 기록을 만들어 쓴다."""
import numpy as np, pytest
import exp_oscgrid as O, segment_rule as SR
pytest.importorskip('comtrade')


def write(d, name, kind, fs=1600, cyc=40):
    n = cyc*fs//50; t = np.arange(n)/fs; rng = np.random.default_rng(1); ev = (t >= .3) & (t < .4); A = {p: np.sin(2*np.pi*50*t+q) for p, q in zip('ABC', (0, -2*np.pi/3, 2*np.pi/3))}
    if kind == 'dip': A = {p: v*np.where(ev, .5, 1) for p, v in A.items()}
    if kind == 'earth': z = -A['A']*ev; A = {p: v+z for p, v in A.items()}      # 비접지 1선 지락: 세 상에 같은 전압이 더해진다
    code = {'dip': '2_3', 'earth': '2_1_1'}.get(kind); st = [f'MLsignal_1_{code}'] if code else ['IFB 1']; bit = ev if code else np.zeros(n)
    V = np.array([100*A[p]+rng.normal(0, .1, n) for p in 'ABC']); I = np.round(V*100).astype(int)
    c = ['OSC,1,2013', '4,3A,1D']+[f'{i+1},U | BusBar-1 | phase: {p},,,V,0.01,0,0,-999999,999999,1,1,S' for i, p in enumerate('ABC')]+[f'1,{st[0]},,,0', '50', '1', f'{fs},{n}', '01/01/2020,00:00:00.000000', '01/01/2020,00:00:00.000000', 'ASCII', '1', '0,0', '0,0']
    (d/f'{name}.cfg').write_text('\n'.join(c)+'\n'); (d/f'{name}.dat').write_text('\n'.join(f'{i+1},{int(i*1e6/fs)},{I[0, i]},{I[1, i]},{I[2, i]},{int(bit[i])}' for i in range(n))+'\n')


@pytest.mark.parametrize('fs', [1600, 4000])
def test_windows(tmp_path, fs):
    for k in ('dip', 'earth', 'none'): write(tmp_path, k, k, fs)
    r = {k: O.windows(str(tmp_path/f'{k}.cfg')) for k in ('dip', 'earth', 'none')}; assert all(w is None for _, w in r.values())
    P = lambda k, v, l: [SR.classify(SR.extract(q[6], q[5])) for q in r[k][0] if q[3] == v and q[1] == l]
    assert set(P('dip', '상전압', '전압 강하')) == {1} and set(P('dip', '선간전압', '전압 강하')) == {1}
    assert 0 not in P('earth', '상전압', '1선 지락') and set(P('earth', '선간전압', '1선 지락')) == {0}      # 선간전압은 그대로
    for k in r:
        for v in ('상전압', '선간전압'): assert set(P(k, v, '라벨 없음')) == {0}
