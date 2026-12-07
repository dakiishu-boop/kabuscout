"""ジャーナル §122: 下落の幅をそろえた比較と、S&P500＋AI の組み合わせ（種42 の週ごとの資産）。
使い方: python research/index_match_122.py <kabuscout-backup の写し> <core_indices.parquet>
"""
import json, numpy as np, pandas as pd
import sys
B=sys.argv[1].rstrip('/')+'/'  # kabuscout-backup の写し（backtest.json・stop_seeds.json）
bt=json.load(open(B+'backtest.json'))
ai=pd.Series({pd.Timestamp(d):v for d,v in bt['curve']['ai']}).sort_index()
ix=pd.read_parquet(sys.argv[2]).ffill()  # data/core_indices.parquet
v=(ix.spx_tr*ix.usdjpy).dropna()
cal=pd.bdate_range('2007-12-01','2026-11-09')
pos=v.index.searchsorted(cal,side='left')-1
d=pd.Series(v.to_numpy()[pos],index=cal)
dr=d.pct_change().fillna(0)-0.001/250
spd=(1+dr).cumprod()
sp=spd.resample('W-FRI').last()
END=pd.Timestamp('2026-11-06')
ai=ai[ai.index<=END]; sp=sp.reindex(ai.index)
assert sp.notna().all()
ra=ai.pct_change().fillna(0); rs=sp.pct_change().fillna(0)
# S&P MA signal (yen weekly), computed on full history before 2008
spfull=spd.resample('W-FRI').last()
below=(spfull<spfull.rolling(40).mean()).reindex(ai.index)

def after_tax(eq,rate=0.20315):
    after,carry,prev=float(eq.iloc[0]),[],float(eq.iloc[0])
    for y,g in eq.groupby(eq.index.year):
        r=float(g.iloc[-1])/prev-1; prev=float(g.iloc[-1]); gain=after*r; after+=gain
        carry=[(yy,a) for yy,a in carry if y-yy<=3]
        if gain<0: carry.append((y,-gain)); continue
        for k,(yy,a) in enumerate(carry):
            u=min(gain,a); gain-=u; carry[k]=(yy,a-u)
        carry=[(yy,a) for yy,a in carry if a>0]; after-=gain*rate
    yrs=(eq.index[-1]-eq.index[0]).days/365.25
    return (after/float(eq.iloc[0]))**(1/yrs)-1
def st(eq,at=None):
    yrs=(eq.index[-1]-eq.index[0]).days/365.25
    cagr=(eq.iloc[-1]/eq.iloc[0])**(1/yrs)-1; dd=(eq/eq.cummax()-1).min()
    ends=eq.groupby(eq.index.year).last(); yr=ends/np.r_[eq.iloc[0],ends.to_numpy()[:-1]]-1
    r=eq.pct_change().dropna()
    return dict(cagr=cagr, at=at if at is not None else cagr, dd=dd, worst=yr.min(), sharpe=r.mean()/r.std()*np.sqrt(52), calmar=cagr/abs(dd))
def eqf(r): return (1+r).cumprod()
def lev(r,L,c): return L*r-(max(L,1)-1)*c/52
def win(r,start): k=r.index>=pd.Timestamp(start); x=r[k].copy(); x.iloc[0]=0; return x
P={'全期間':'2008-01-04','2019〜':'2019-01-04'}
out={}
def rep(name,fn):  # fn(period_returns_dict)-> (eq, at)
    out[name]={}
    for p,s in P.items():
        eq,at=fn(s); out[name][p]=st(eq,at)
# taxable / NISA wrappers
rep('S&P500（NISA）',lambda s:(eqf(win(rs,s)),None))
rep('AI 種42（課税）',lambda s:(eqf(win(ra,s)),after_tax(eqf(win(ra,s)))))
ddsp=st(eqf(rs))['dd']; ddai=st(eqf(ra))['dd']
from scipy.optimize import brentq
res1={}
for c in (0.0,0.028):
    L=brentq(lambda L: st(eqf(lev(ra,L,c)))['dd']-ddsp,1,6)
    res1[c]=L
    rep(f'1a AI×{L:.2f}（金利{c*100:.1f}%・課税）',lambda s,L=L,c=c:(eqf(win(lev(ra,L,c),s)),after_tax(eqf(win(lev(ra,L,c),s)))))
w=brentq(lambda w: st(eqf(w*rs))['dd']-ddai,0.05,1)
rep(f'1b S&P500 {w*100:.0f}%＋現金（NISA）',lambda s:(eqf(win(w*rs,s)),None))
# combos: sleeves with tax: AI sleeve taxed yearly; index NISA. annual rebalance at year start on after-tax values.
def combo(rsI,rA,share_fn,s):
    rI=win(rsI,s); rA=win(rA,s)
    pre=[];post=[]; Vpre=1.0;Vpost=1.0; carry=[]
    idx=rI.index
    for y,g in rI.groupby(idx.year):
        gi=rI.loc[g.index]; ga=rA.loc[g.index]
        sh=share_fn(y)
        for V,lst,tax in ((Vpre,pre,False),(Vpost,post,True)):
            I=V*sh*np.cumprod(1+gi); A=V*(1-sh)*np.cumprod(1+ga)
            tot=I+A
            if tax:
                gain=A.iloc[-1]-V*(1-sh)
                carry=[(yy,a) for yy,a in carry if y-yy<=3]
                if gain<0: carry.append((y,-gain))
                else:
                    for k,(yy,a) in enumerate(carry):
                        u=min(gain,a); gain-=u; carry[k]=(yy,a-u)
                    carry=[(yy,a) for yy,a in carry if a>0]
                    tot=tot.copy(); tot.iloc[-1]-=gain*0.20315
            lst.append(tot)
        Vpre=pre[-1].iloc[-1]; Vpost=post[-1].iloc[-1]
    e1=pd.concat(pre); e2=pd.concat(post)
    yrs=(e2.index[-1]-e2.index[0]).days/365.25
    return e1, e2.iloc[-1]**(1/yrs)-1
for sh in (0.3,0.5,0.7):
    rep(f'2a S&P500 {int(sh*100)}%＋AI {int(100-sh*100)}%',lambda s,sh=sh: combo(rs,ra,lambda y:sh,s))
# timing: weekly switch; position for week t decided by below at t-1
sig=below.shift(1).fillna(False).astype(bool)
def timing(dest,s):
    rI=win(rs,s); rA=win(ra,s); g=sig.reindex(rI.index)
    r=np.where(g, rA if dest=='AI' else 0.0, rI); r=pd.Series(r,index=rI.index); r.iloc[0]=0
    eq=eqf(r)
    # tax: only AI-held weeks gains taxed: approximate by AI-part returns accumulated per year
    if dest=='AI':
        V=1.0; carry=[]; 
        for y,gg in r.groupby(r.index.year):
            m=g.loc[gg.index]
            ai_part=np.prod(1+gg[m])-1; ix_part=np.prod(1+gg[~m])-1
            # sequence: approximate value effect
            gain=V*(1+ix_part)*ai_part  # AI gain measured in yen on avg value
            V=V*(1+ix_part)*(1+ai_part)
            carry=[(yy,a) for yy,a in carry if y-yy<=3]
            if gain<0: carry.append((y,-gain)); continue
            for k,(yy,a) in enumerate(carry):
                u=min(gain,a); gain-=u; carry[k]=(yy,a-u)
            carry=[(yy,a) for yy,a in carry if a>0]; V-=gain*0.20315
        yrs=(eq.index[-1]-eq.index[0]).days/365.25; at=V**(1/yrs)-1
    else: at=None
    return eq,at
rep('2b 下げ相場だけ AI',lambda s:timing('AI',s))
rep('2b 下げ相場だけ現金',lambda s:timing('cash',s))
print('S&P DD',ddsp,'AI DD',ddai,'L',res1,'w',w, 'below share',sig.mean())
rows=[]
for n,dct in out.items():
    for p,m in dct.items():
        rows.append([n,p]+[round(m[k]*100,1) if k not in('sharpe','calmar') else round(m[k],2) for k in ('cagr','at','dd','worst','sharpe','calmar')])
df=pd.DataFrame(rows,columns=['案','期間','年率','税引後','最大下落','最悪の年','シャープ','カルマー'])
pd.set_option('display.width',200); pd.set_option('display.unicode.east_asian_width',True)
print(df.to_string(index=False))
df.to_csv('/tmp/an/res.csv',index=False)
# 7-seed rough: L to match S&P dd from dd ratio
s7=json.load(open(B+'stop_seeds.json'))['seeds']
for x in s7:
    L=ddsp/x['max_dd']; print(x['seed'], 'L~%.2f'%L, 'cagr~%.1f%%'%(100*((1+x['cagr'])**L*1-1) if False else 100*x['cagr']*L))
