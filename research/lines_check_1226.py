"""外から来た「劣化の監視線」の案（2026-12-26）の、線に当たる確率。前向きの成績は使わない。ぶれは記録の値（選ぶ力の1年平均 0.16%、カメの差 年 9.4%）。"""
import numpy as np
from math import erf,sqrt
P=lambda z:.5*(1+erf(z/sqrt(2)))

def main():
    sy=.16; s6=sy*sqrt(2); s24=sy/sqrt(2); b=.285
    lev=[0,.15,.285,.40,.63]
    print("本当の力        ",lev)
    def row(n,line,s): print(f"{n:44s} 線 {line:+.3f} ",[f"{P((line-l)/s):.0%}" for l in lev])
    row("今の正式な線 12か月<=0",0,sy)
    row("案・標準 12か月 <.15 の点だけ",.15,sy)
    row("案・標準 2つの条件(z=1.645)",min(.15,b-1.645*sy),sy)
    row("案・標準 2つの条件(t11=1.796)",min(.15,b-1.796*sy),sy)
    row("  基準のぶれも入れる(2年)",min(.15,b-1.645*sqrt(sy**2+s24**2)),sy)
    row("案・中間 6か月 片側1%",b-2.326*s6,s6)
    row("案・厳しめ 6か月 片側5%",min(.20,b-1.645*s6),s6)
    row("手引き 6か月<=-.10",-.10,s6)
    row("案・緩め 2年<.10",.10,s24)
    for l in (.30,.40,.50): print(f"回復の線 12か月>={l}",[f"{1-P((l-x)/sy):.0%}" for x in lev])
    # 月12点の NW(遅れ2) t の誤り: 本当は .285 のまま
    rng=np.random.default_rng(0); N=200000; sm=sy*sqrt(12)
    for rho in (0,.15,.3):
        e=rng.standard_normal((N,13+50)); x=np.zeros((N,12)); v=np.zeros(N)
        for t in range(62):
            v=rho*v+e[:,t]*sqrt(1-rho**2)
            if t>=50: x[:,t-50]=v
        k=sm/ sqrt((1+rho)/(1-rho))   # 年の平均のぶれをおよそ .16 にそろえる
        y=x*k; m=y.mean(1); u=y-m[:,None]
        g=[(u*u).mean(1)]+[(u[:,j:]*u[:,:-j]).sum(1)/12 for j in (1,2)]
        lr=g[0]+2*(2/3*g[1]+1/3*g[2]); t=m/np.sqrt(np.maximum(lr,1e-9)/12)
        for l in (0,.15,.285):
            mm=m+l; tt=(mm-b)/np.sqrt(np.maximum(lr,1e-9)/12)
            print(f"NW 月の相関{rho} 本当{l:+.3f}: t<-1.645 {np.mean(tt<-1.645):.0%} / <.15 も {np.mean((tt<-1.645)&(mm<.15)):.0%} / 今の線<=0 {np.mean(mm<=0):.0%}")
    # カメ: 年の差のぶれ 9.4
    T=[0,2,5,10]; e=rng.standard_normal((N,3))*9.4
    print("カメ 本当の差",T)
    for n,f in (("1年<=-14(今の線)",lambda z:z[:,0]<=-14),("1年<=0(厳しめ)",lambda z:z[:,0]<=0),("2年<=0",lambda z:z[:,:2].mean(1)<=0),("3年<+2",lambda z:z.mean(1)<2),("2年<=0 か 3年<+2(標準)",lambda z:(z[:,:2].mean(1)<=0)|(z.mean(1)<2)),("3年<=0(緩め)",lambda z:z.mean(1)<=0)): print(f"{n:28s}",[f"{f(e+t).mean():.0%}" for t in T])


if __name__ == "__main__":
    main()
