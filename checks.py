"""Automated regression checks. Execute after evaluation."""
from evaluate import *
import hashlib, json
def main():
    read=lambda name:list(csv.DictReader((OUT/(name+'.csv')).open()))
    eps=read('episodes');summary=read('summary');jobs=read('by_seed')
    assert len(eps)==(len(CFG['variants'])*len(CFG['seeds'])+2)*len(T['scenes'])*3*T['episodes']
    vals={}
    for key in CFG['variants']:
        for seed in CFG['seeds']:
            with (ROOT/'logs'/f'{key}_{seed}.csv').open() as log:
                ls=list(csv.DictReader(log))
            assert len(ls)==P['iterations'] and int(ls[-1]['steps'])==P['iterations']*P['n_envs']*C['horizon']
            net=load(key,seed)
            cp=torch.load(ROOT/'policies'/f'{key}_{seed}.pt',weights_only=True)
            assert cp['config_sha256']==hashlib.sha256((ROOT/'configs/experiment.json').read_bytes()).hexdigest()
        for scene in T['scenes']:
            h=[r for r in eps if r['method']==key and r['scene']==scene]
            assert len(h)==3*T['episodes']*len(CFG['seeds'])
            row=next(r for r in summary if r['method']==key and r['scene']==scene)
            for m in ('v_rmse','tilt_deg','height_mm','slew_rms','fail'):
                a=[np.mean([float(v[m]) for v in h if int(v['seed'])==seed]) for seed in CFG['seeds']]
                np.testing.assert_allclose([np.mean(a),np.var(a,ddof=1)],[float(row[m]),float(row[m+'_var'])],atol=1.e-10)
    net=load('MI',CFG['seeds'][0])
    dom=get_domain('grade')[:12].copy();inv=dom.copy();inv[:,11]*=-1
    p=rollout(net,'MI',dom);q=rollout(net,'MI',inv)
    signs=np.array([1,-1,1,1,-1,1,-1,1,-1,-1,1,-1])
    vals['mirrored_body_max_abs']=float(np.max(np.abs(p['s'][:,:,:12]*signs-q['s'][:,:,:12])))
    assert vals['mirrored_body_max_abs']<1.e-4
    for scene in T['scenes']:
        a=np.load(OUT/f'{scene}_MI_17_0.npz')
        assert not a['s'][:,23].any()
        forces=a['d'][:,3:9].reshape(-1,3)
        assert np.all(forces[:,2]>=0.) and np.all(np.linalg.norm(forces[:,:2],axis=1)<=a['domain'][1]*forces[:,2]+1e-6)
        np.testing.assert_allclose(a['o'][1:,15:21],a['a'][:-1],atol=1e-7)
        # Saved test trajectories and reported summary use the same convention.
        m=metrics({k:a[k][:,None] for k in ('s','d','r')},0,scene)
        gold=next(r for r in eps if (r['scene'],r['seed'],r['method'],r['episode'])==(scene,'17','MI','0'))
        for k,v in m.items():np.testing.assert_allclose(v,float(gold[k]),atol=1e-7,equal_nan=True)
    vals.update(episodes=len(eps),train_steps_per_run=P['iterations']*P['n_envs']*C['horizon'],accounted_runs=len(CFG['variants'])*len(CFG['seeds']),max_stance_reach_ratio=max(float(e['reach_max']) for e in eps))
    print(json.dumps(vals,indent=2));(OUT/'checks.json').write_text(json.dumps(vals,indent=2))
if __name__=='__main__':main()
