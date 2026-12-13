import json, sys, numpy as np
g=[json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
t3=sorted([x for x in g if x['key']=='groups_3'],key=lambda x:x['id'])
t10=sorted([x for x in g if x['key']=='groups_10'],key=lambda x:x['id'])
assert len(t3)==100 and len(t10)==30 and not any(x.get('incomplete') for x in g)
M=[('sharpe_annual',lambda d:d['sharpe_annual'],'年率Sharpe（主）'),('max_dd',lambda d:-d['max_dd'],'最大下落（参考）'),('t_stat',lambda d:d['t_stat'],'t（参考）'),('last30_sharpe_annual',lambda d:d['last30_sharpe_annual'],'最後の30%の年率Sharpe（参考）'),('cagr',lambda d:d['cagr'],'年率リターン（参考）')]
rng=np.random.default_rng(0)
def sd(a): return float(np.std(a,ddof=1))
def desc(v):
    v=np.asarray(v); return dict(n=len(v),sd=sd(v),p05=float(np.quantile(v,.05)),p95=float(np.quantile(v,.95)),min=float(v.min()),max=float(v.max()),median=float(np.median(v)))
out={'B':10000,'seed':0}
for key,f,name in M:
    a=np.array([f(d) for d in t10]); b=np.array([f(d) for d in t3])
    r=np.array([sd(rng.choice(a,len(a)))/sd(rng.choice(b,len(b))) for _ in range(10000)])
    o=dict(name=name,ten=desc(a),three=desc(b),sd_ratio=sd(a)/sd(b),ci95=np.quantile(r,[.025,.975]).tolist())
    out[key]=o
    print(f"{name}: 比 {o['sd_ratio']:.3f} 区間 {o['ci95'][0]:.3f}〜{o['ci95'][1]:.3f} | 3本 sd {o['three']['sd']:.4f} 5-95% {o['three']['p05']:.3f}〜{o['three']['p95']:.3f} 中央 {o['three']['median']:.3f} | 10本 sd {o['ten']['sd']:.4f} 5-95% {o['ten']['p05']:.3f}〜{o['ten']['p95']:.3f} 中央 {o['ten']['median']:.3f}")
s=out['sharpe_annual']; out['judgement']='10本は3本よりぶれを減らす' if s['ci95'][1]<1.0 else '3本との差は示せない'
print(out['judgement'])
json.dump(out,open(sys.argv[2],'w'),ensure_ascii=False,indent=1)
