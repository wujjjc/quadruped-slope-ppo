"""Paired evaluation. CSV is per-episode first, then per training seed, then sample variance."""
import csv
from simulator import *
from policy import load,torch
OUT=ROOT/'results'
def rowfile(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf8') as f:
        obj=csv.DictWriter(f,fieldnames=list(rows[0]));obj.writeheader();obj.writerows(rows)
def rms(x):return float(np.sqrt(np.mean(x*x)))
def get_domain(scene):
    return np.concatenate([scenarios(np.random.default_rng(T['seed']+offset),T['episodes'],scene=scene) for offset in range(3)])
@torch.inference_mode()
def rollout(net,key,dom):
    env=Sim(key,dom);states=[];diag=[];rewards=[];acts=[];obss=[]
    for t in range(C['horizon']):
        obs=env.observe().copy()
        ac=net.act(torch.from_numpy(obs)).numpy() if net is not None else np.zeros((len(dom),6),np.float32)
        obss.append(obs);acts.append(ac);rewards.append(env.step(ac).copy())
        states.append(env.s.copy());diag.append(env.diag.copy())
    return {k:np.stack(v) for k,v in [('s',states),('d',diag),('a',acts),('r',rewards),('o',obss)]}
def metrics(data,j,scene):
    s=data['s'][:,j];d=data['d'][:,j];k=T['warmup'];dt=C['dt'];e=s[:,3]-d[:,0]
    dist=float(s[-1,0])
    # The recovery endpoint is the first start of a full in-band window.
    start=T['event']+(D['push_steps'] if scene=='push' else 0);w=T['window']
    ok=np.convolve((np.abs(e[start:])<T['tol']).astype(int),np.ones(w,dtype=int),mode='valid')
    hits=np.where(ok==w)[0];event=scene in ('push','step')
    return dict(v_rmse=rms(e[k:]),tilt_deg=float(np.rad2deg(np.sqrt(np.mean(np.sum(s[k:,6:8]**2,axis=1))))),
                height_mm=1000*rms(s[k:,2]-C['height']),bias_last=float(np.mean(e[-50:])),
                slew_rms=float(np.sqrt(np.mean(d[k:,25]))),torque_rms=rms(d[k:,11:17]),clip_rate=float(d[k:,9:11].mean()),
                reach_max=float(d[:,17:19].max()),distance=dist,fail=float(s[-1,23]),return_per_step=float(data['r'][:,j].mean()),
                recovery_sec=(float((hits[0] if len(hits) else len(e)-start)*dt) if event else float('nan')),
                recovery_ok=(float(bool(len(hits))) if event else float('nan')))
def main():
    OUT.mkdir(exist_ok=True);episodes=[];seeds=[];summary=[];inputs=[];sym=[]
    for scene in T['scenes']:
        for i,b in enumerate(get_domain(scene)):
            inputs.append(dict(scene=scene,episode=i,eval_seed=T['seed']+i//T['episodes'],**dict(zip('mass mu gain drag slope_rad push_N cmd_a cmd_b switch_step push_start push_end side'.split(),b))))
    rowfile('scenarios.csv',inputs)
    for key in list(CFG['variants'])+['Ponly','PIonly']:
        learned=key in CFG['variants']
        for seed in (CFG['seeds'] if learned else [-1]):
            net=load(key,seed) if learned else None
            for scene in T['scenes']:
                dom=get_domain(scene); who=key if learned else ('I' if key=='PIonly' else 'B')
                data=rollout(net,who,dom)
                if seed==CFG['seeds'][0] and key in ['B','MI']:
                    np.savez_compressed(OUT/f'{scene}_{key}_{seed}_0.npz',domain=dom[0],**{k:v[:,0] for k,v in data.items()})
                if learned and scene=='grade':
                    with torch.inference_mode():
                        obs=torch.from_numpy(data['o'].reshape(-1,21))
                        residual=(net.act(obs*net.mx)-net.act(obs)*net.ma).abs()
                    sym.append(dict(method=key,seed=seed,mirror_max=residual.max().item(),mirror_mean=residual.mean().item()))
                these=[]
                for j in range(len(dom)):
                    met=metrics(data,j,scene)
                    episodes.append(dict(method=key,seed=seed,scene=scene,episode=j,eval_seed=T["seed"]+j//T["episodes"],**met));these.append(met)
                fields=list(these[0])
                avg={k:np.mean([r[k] for r in these]) for k in fields}
                seeds.append(dict(method=key,seed=seed,scene=scene,episodes=len(these),**avg))
        for scene in T['scenes']:
            ss=[r for r in seeds if r['method']==key and r['scene']==scene]
            out=dict(method=key,scene=scene,n_seeds=len(ss) if learned else 0)
            for k in fields:
                a=[r[k] for r in ss]
                out[k]=np.mean(a);out[k+'_var']=np.var(a,ddof=1) if learned else float('nan')
            summary.append(out)
            print(key,scene,*[f'{out[k]:.5f}' for k in ['v_rmse','tilt_deg','height_mm','slew_rms','return_per_step','recovery_sec','recovery_ok','fail']])
    blocks=[]
    for base in seeds:
        for eid in range(T['seed'],T['seed']+3):
            sub=[v for v in episodes if v['method']==base['method'] and v['seed']==base['seed'] and v['scene']==base['scene'] and v['eval_seed']==eid]
            assert len(sub)==T['episodes']
            blocks.append(dict(method=base['method'],scene=base['scene'],seed=base['seed'],eval_seed=eid,**{k:np.mean([r[k] for r in sub]) for k in fields}))
    rowfile('by_test_seed.csv',blocks)
    rowfile('episodes.csv',episodes);rowfile('by_seed.csv',seeds);rowfile('summary.csv',summary);rowfile('mirror.csv',sym)
if __name__=='__main__':main()
