"""Regression: the generalized executor reproduces stored trials of the paper's study bit for bit
(paper libraries, both targets, D+E+T8 and D+T8 with the guard, eight trials each)."""
import numpy as np,json,sys
TOL=len(sys.argv)>1 and sys.argv[1]=='tol'   # `python check_executor.py tol`: the executor with the stop tolerance
if TOL:import execute_tol as execute
else:import execute
ROOT=execute.ROOT
SRC=ROOT.parent/'meeting_double_nmpc_rk4';out={}
for target,name in ((0,'down'),(1,'up')):
    for arm in ('D+E+T8','D+T8','D+E'):
        ids=[]
        for i in range(500):
            with np.load(SRC/'results'/'main'/'main'/name/arm/f'{i}.npz') as d:
                if d['metrics'][0]>0 and d['metrics'][1]<400:ids.append(i)
            if len(ids)==8:break
        r=execute.run_job(dict(study='regress_tol' if TOL else 'regress',library=str(SRC/'reuse'),target=target,arm=arm,clock='main',ids=ids,horizon=10000.,protocol=1,seed=0,interrupt=True,kappa=1.,guard=True))
        same=[]
        for i in ids:
            with np.load(SRC/'results'/'main'/'main'/name/arm/f'{i}.npz') as a, np.load(ROOT/'results'/('regress_tol' if TOL else 'regress')/'main'/name/arm/f'{i}.npz') as c:
                same.append(bool(np.array_equal(a['metrics'],c['metrics']) and np.array_equal(a['score'],c['score']) and np.array_equal(a['actions'],c['actions'],equal_nan=True)))
        out[f'{name}/{arm}']=dict(ids=ids,bitwise_equal=same);print(name,arm,ids,same,flush=True)
(ROOT/('check_executor_tol.json' if TOL else 'check_executor.json')).write_text(json.dumps(out,indent=1)+'\n')
print('ALL EQUAL' if all(all(v['bitwise_equal']) for v in out.values()) else 'MISMATCH')
