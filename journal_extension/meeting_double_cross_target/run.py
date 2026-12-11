"""Cross-target policy comparison: executor, stop rule, guard, horizon (10,000 s), exploration protocol
(kappa = 1), per-trial draws and the 500 initial states are those of ../meeting_double_nmpc_rk4.
Only the library differs: libraries/<source>_to_<target> (construct.py)."""
import argparse,concurrent.futures,json,sys,time
if '--tol' in sys.argv:import execute_tol as execute   # stop test with a tolerance of 1e-12 J (see README)
else:import execute
import benchmark as b
ROOT=execute.ROOT
PRIMARY=['D','D+E','D+T8','D+E+T8']

def jobs(pairs,arms,ids):
    return [dict(study=f'{s}_to_{t}',library=str(ROOT/'libraries'/f'{s}_to_{t}'),target=b.NAMES.index(t),arm=arm,clock='main',ids=ids[k:k+4],horizon=10000.,protocol=1,seed=0,interrupt=True,kappa=1.,guard=True)
            for arm in arms for (s,t) in pairs for k in range(0,len(ids),4)]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('pairs',nargs='+',help='source:target, e.g. up:down');ap.add_argument('--workers',type=int,default=14)
    ap.add_argument('--arms',default=','.join(PRIMARY));ap.add_argument('--first',type=int,default=0);ap.add_argument('--last',type=int,default=500);ap.add_argument('--tol',action='store_true');a=ap.parse_args()
    J=jobs([tuple(p.split(':')) for p in a.pairs],a.arms.split(','),list(range(a.first,a.last)));print(json.dumps(dict(jobs=len(J),trials=sum(len(j['ids']) for j in J))),flush=True);t0=time.monotonic();done=0
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for f in concurrent.futures.as_completed([pool.submit(execute.run_job,j) for j in J]):
            r=f.result();done+=len(r['ids']);print(json.dumps(dict(**r,done=done,elapsed=round(time.monotonic()-t0,1))),flush=True)
    print('Complete',done,flush=True)

if __name__=='__main__':main()
