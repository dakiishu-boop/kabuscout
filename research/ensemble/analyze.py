import json, sys, numpy as np
base=[json.loads(l) for l in open(sys.argv[1]) if json.loads(l)['order']!='stable']
mem=[json.loads(l) for l in open(sys.argv[2])]
ens=[json.loads(l) for l in open(sys.argv[3])] if len(sys.argv)>3 else []
mem={d['i']:d for d in mem}; mem=list(mem.values())
M=[('max_dd',lambda d:-d['max_dd'],'最大下落'),('sharpe_annual',lambda d:d['sharpe_annual'],'年率Sharpe'),('t_stat',lambda d:d['t_stat'],'t'),('last30_sharpe_annual',lambda d:d['last30_sharpe_annual'],'最後の30%の年率Sharpe'),('cagr',lambda d:d['cagr'],'年率リターン')]
groups=[('1本の30回（基準）',base),('1本の300回（参考）',mem),('10本×30組',[e for e in ens if e.get('size')==10 and not e.get('incomplete')]),('30本×10組',[e for e in ens if e.get('size')==30 and not e.get('incomplete')])]
rng=np.random.default_rng(0)
def sd(a): return float(np.std(a,ddof=1))
def boot_ratio(a,b,B=10000):
    a=np.asarray(a);b=np.asarray(b)
    r=[sd(rng.choice(a,len(a)))/sd(rng.choice(b,len(b))) for _ in range(B)]
    return np.quantile(r,[0.025,0.975]).tolist()
out={}
for key,f,name in M:
    out[key]={}
    bvals=[f(d) for d in base]
    for g,rows in groups:
        v=np.array([f(d) for d in rows])
        if len(v)<2: continue
        o=dict(n=len(v),sd=sd(v),p05=float(np.quantile(v,.05)),p95=float(np.quantile(v,.95)),min=float(v.min()),max=float(v.max()),median=float(np.median(v)),iqr=float(np.quantile(v,.75)-np.quantile(v,.25)))
        o['sd_ratio_vs_base']=o['sd']/sd(bvals)
        if g!='1本の30回（基準）': o['sd_ratio_ci95']=boot_ratio(v,bvals)
        out[key][g]=o
json.dump(out,open(sys.argv[4] if len(sys.argv)>4 else '/dev/stdout','w'),ensure_ascii=False,indent=1)
for key,f,name in M:
    print('##',name)
    for g,o in out[key].items():
        print(f"  {g}: n={o['n']} sd={o['sd']:.4f} 比={o['sd_ratio_vs_base']:.2f} {['%.2f'%x for x in o.get('sd_ratio_ci95',[])]} 5-95%={o['p05']:.3f}〜{o['p95']:.3f} min-max={o['min']:.3f}〜{o['max']:.3f} 中央={o['median']:.3f}")
