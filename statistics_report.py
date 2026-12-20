"""Report-level contrasts; three paired training seeds, Student t(2, .975)."""
import csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(f):
    with f.open() as stream:return list(csv.DictReader(stream))
def write(f,items):
    with f.open('w',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=list(items[0]));out.writeheader();out.writerows(items)
def main():
    res=ROOT/'results';data=read(res/'by_seed.csv')
    def v(k,s,t):
        vals=sorted((int(a['seed']),float(a[t])) for a in data if a['method']==k and a['scene']==s)
        assert [x[0] for x in vals]==[17,29,43]
        return np.array([x[1] for x in vals])
    pairs=[]
    for sc in ('flat','grade','push','step'):
        for left,right in [('B','MI'),('B','I'),('B','M'),('I','MI'),('MI0','MI')]:
            for key in ('v_rmse','tilt_deg','height_mm','slew_rms','bias_last','clip_rate','torque_rms')+(('recovery_sec','recovery_ok') if sc in ('push','step') else ()):
                x=v(left,sc,key); y=v(right,sc,key);delta=x-y; half=4.30265272975*delta.std(ddof=1)/np.sqrt(3.)
                pairs.append(dict(scene=sc,contrast=left+'-'+right,metric=key,mean_diff=delta.mean(),
                  variance_diff=delta.var(ddof=1),lower95=delta.mean()-half,upper95=delta.mean()+half,
                  diff17=delta[0],diff29=delta[1],diff43=delta[2]))
    write(res/'contrasts.csv',pairs)
    curves=[]
    for k in ('B','M','I','MI','MI0'):
        logs=[read(ROOT/'logs'/f'{k}_{s}.csv') for s in (17,29,43)]
        for parts in zip(*logs):
            r=dict(method=k,iteration=int(parts[0]['iter']))
            for var in ('reward_mean','vx_rmse','val_reward','val_rmse','fall_frac'):
                vals=[float(a[var]) for a in parts if a[var]]
                r[var]=np.mean(vals) if vals else ''
            curves.append(r)
    write(res/'training_means.csv',curves)
    print('contrasts', len(pairs), 'training rows', len(curves))
if __name__=='__main__':main()
