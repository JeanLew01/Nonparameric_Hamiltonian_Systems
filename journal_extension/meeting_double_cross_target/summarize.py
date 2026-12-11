"""Summary of the cross-target runs, next to the paper's own-demonstration numbers (../meeting_double_nmpc_rk4/summary_500.json)."""
from pathlib import Path
import json,math,sys
import numpy as np
ROOT=Path(__file__).resolve().parent;PAPER=ROOT.parent/'meeting_double_nmpc_rk4';N=500;HORIZON=10000.
ARMS=['D','D+E','D+T8','D+E+T8'];CHECK=[100.,300.,1000.,3000.,10000.]

def wilson(k,n,z=1.959963984540054):
    p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [c-h,c+h]

def load(study,name,arm):
    M=[];mean=None;rows=set();nact=0
    for i in range(N):
        with np.load(ROOT/'results'/study/'main'/name/arm/f'{i}.npz') as d:
            s=np.maximum(d['score'].astype(np.float64),0);mean=s if mean is None else mean+s;M.append(d['metrics'].copy())
            a=d['actions'];nact+=len(a);rows|=set(d['library_rows'][a[:,5].astype(int)].tolist()) if len(a) else set()
    return np.array(M),mean/N,rows,nact

def main():
    paper=json.loads((PAPER/'summary_500.json').read_text())['summary'];out={};curves={}
    studies=sorted(p.name for p in (ROOT/'results').iterdir() if p.is_dir() and not p.name.startswith('regress')) if (ROOT/'results').is_dir() else []
    for study in studies:
        source,name=study.split('_to_')
        for arm in ARMS:
            folder=ROOT/'results'/study/'main'/name/arm
            if not all((folder/f'{i}.npz').exists() for i in range(N)):print('incomplete, skipped:',study,arm);continue
            M,mean,rows,nact=load(study,name,arm);hit=M[:,0]>0;acted=M[:,2]>=0;t=np.arange(len(mean))*.1
            curves[f'{study}_{arm}_V']=mean[::10];curves[f'{study}_{arm}_success']=(np.searchsorted(np.sort(M[hit,1]),t,side='right')/N)[::10]
            out[f'{study}/{arm}']=dict(n=N,hits=int(hit.sum()),success_interval_95=wilson(int(hit.sum()),N),restricted_mean_time=float(M[:,1].mean()),
                median_time_of_hits=float(np.median(M[hit,1])) if hit.any() else None,never_act=int((~acted).sum()),never_act_and_miss=int((~acted&~hit).sum()),
                median_first_action_time=float(np.median(M[acted,2])) if acted.any() else None,band_entered=int(np.sum(M[:,3]>=0)),band_entered_and_miss=int(np.sum((M[:,3]>=0)&~hit)),
                actions=int(nact),mean_actions_per_trial=float(M[:,4].mean()),actions_increasing_V=int(M[:,6].sum()),starts_outside_support=int(M[:,7].sum()),safety_exits=int(np.sum(M[:,13]<0)),
                max_path_energy=float(M[:,8].max()),max_energy_work_residual=float(np.max(np.abs(M[:,12]))),
                hits_by={str(int(c)):int(np.sum(hit&(M[:,1]<=c))) for c in CHECK},residual_at={str(int(c)):float(mean[int(round(c/.1))]) for c in CHECK},
                paper_own_demonstrations=({k:paper[f'{name}/{arm}'][k] for k in ('hits','restricted_mean_time','median_first_action_time')} if f'{name}/{arm}' in paper else None))
    if not out:print('no complete study under results/ (the per-trial files are produced by run.py); summary_500.json left unchanged');return
    (ROOT/'summary_500.json').write_text(json.dumps(out,indent=1)+'\n')
    if curves:np.savez_compressed(ROOT/'mean_curves_500.npz',time=np.arange(len(next(iter(curves.values()))))*1.,**curves)
    print(f"{'library -> target / policy':28s} {'hits':>4s} {'mean time':>9s} {'first act':>9s} {'never':>5s} {'band, miss':>10s} {'V up':>4s} {'outside':>7s} {'Emax':>6s} | paper (own demonstrations): hits, mean time, first act")
    for k,v in out.items():
        p=v['paper_own_demonstrations'];fa=v['median_first_action_time']
        print(f"{k:28s} {v['hits']:4d} {v['restricted_mean_time']:9.1f} {(fa if fa is not None else float('nan')):9.1f} {v['never_act']:5d} {v['band_entered_and_miss']:10d} {v['actions_increasing_V']:4d} {v['starts_outside_support']:7d} {v['max_path_energy']:6.1f} | "+(f"{p['hits']:4d} {p['restricted_mean_time']:8.1f} {p['median_first_action_time']:8.1f}" if p else '   (target not in the paper)'))

if __name__=='__main__':main()
