"""From-scratch PPO-Clip + GAE. See Schulman et al. (2017), arXiv:1707.06347.
All rollouts end at the task horizon. Fall is an absorbing state with fixed cost.
"""
import argparse,time,csv,hashlib
from simulator import *
from policy import Policy,torch,nn
@torch.no_grad()
def validate(net,key):
    env=Sim(key,scenarios(np.random.default_rng(P['val_seed']),P['val_n'],1.0))
    total=0.;sqerr=0.
    for t in range(C['horizon']):
        action=net.act(torch.from_numpy(env.observe())).numpy()
        total+=env.step(action).mean()
        sqerr+=np.mean((env.s[:,3]-env.diag[:,0])**2)
    return float(total/C['horizon']),float((sqerr/C['horizon'])**.5)
def train(key,seed):
    torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    rng=np.random.default_rng(seed)
    h=P['hidden'];net=Policy(CFG['variants'][key]['mirror'])
    critic=nn.Sequential(nn.Linear(21,h),nn.Tanh(),nn.Linear(h,h),nn.Tanh(),nn.Linear(h,1))
    optim=torch.optim.Adam([*net.parameters(),*critic.parameters()],lr=P['lr'],eps=1e-5)
    params=[*net.parameters(),*critic.parameters()]
    n=P['n_envs'];T=C['horizon']; N=n*T
    obs=torch.empty(T,n,21);u=torch.empty(T,n,6);lp=torch.empty(T,n);re=torch.empty_like(lp)
    val=torch.zeros(T+1,n);adv=torch.zeros_like(val);err=torch.zeros_like(lp)
    for folder in ['logs','policies']:(ROOT/folder).mkdir(exist_ok=True)
    tag=f'{key}_{seed}';start=time.time()
    with open(ROOT/'logs'/f'{tag}.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('iter steps curriculum sigma lr reward_mean vx_rmse fall_frac pi_loss value_mse clip_frac val_reward val_rmse'.split())
        for it in range(P['iterations']):
            alpha=it/(P['iterations']-1); fcurr=min(1.,alpha/D['expand_until'])
            sigma=P['std']+(P['std_end']-P['std'])*alpha
            lr=P['lr']+(P['lr_end']-P['lr'])*alpha
            optim.param_groups[0]['lr']=lr
            sim=Sim(key,scenarios(rng,n,fcurr)); noise=torch.randn(T,n,6)
            with torch.no_grad():
                for t in range(T):
                    obs[t].copy_(torch.from_numpy(sim.observe()))
                    mu=net(obs[t]); val[t]=critic(obs[t]).flatten()
                    u[t]=mu+sigma*noise[t];lp[t]=-.5*noise[t].square().sum(1)
                    re[t].copy_(torch.from_numpy(sim.step(u[t].tanh().numpy())))
                    err[t].copy_(torch.from_numpy(sim.s[:,3]-sim.diag[:,0]))
                delta=re+P['gamma']*val[1:]-val[:-1]
                for t in reversed(range(T)):adv[t]=delta[t]+P['gamma']*P['lambda']*adv[t+1]
                target=(adv[:-1]+val[:-1]).flatten()
                a=adv[:-1].flatten();a=(a-a.mean())/(a.std()+1e-8)
            x=obs.view(-1,21);y=u.view(-1,6);old=lp.flatten();stat=[]
            for _ in range(P['epochs']):
                for j in torch.randperm(N).split(P['minibatch']):
                    mu=net(x[j]);v=critic(x[j]).flatten()
                    logp=-.5*((y[j]-mu)/sigma).square().sum(1)
                    ratio=(logp-old[j]).exp(); clipped=ratio.clamp(1-P['clip'],1+P['clip'])
                    actor=-torch.minimum(ratio*a[j],clipped*a[j]).mean()
                    vf=(v-target[j]).square().mean()
                    loss=actor+P['vf_coef']*vf
                    optim.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(params,P['grad_norm']);optim.step()
                    stat.append((actor.item(),vf.item(),(ratio!=clipped).float().mean().item()))
            row=[it+1,(it+1)*N,fcurr,sigma,lr,re.mean().item(),err.square().mean().sqrt().item(),sim.s[:,23].mean(),*np.mean(stat,axis=0)]
            assert np.isfinite(row).all()
            if (it+1)%P['val_stride']==0 or it==0:
                row.extend(validate(net,key))
            else:row.extend(['',''])
            w.writerow(row);f.flush()
            if (it+1)%10==0 or it==0:print(tag,it+1,'reward %.4f rmse %.4f dead %.2f time %.1f'%(row[5],row[6],row[7],time.time()-start),flush=True)
    cp={'actor':net.state_dict(),'mirror':net.mirrored,'seed':seed,'variant':key,'iteration':P['iterations'],
        'steps':N*P['iterations'],'config_sha256':hashlib.sha256((ROOT/'configs/experiment.json').read_bytes()).hexdigest()}
    torch.save(cp,ROOT/'policies'/f'{tag}.pt')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--method',nargs='+',default=list(CFG['variants']),choices=list(CFG['variants']))
    parser.add_argument('--seed',nargs='+',type=int,default=CFG['seeds'])
    opt=parser.parse_args()
    for key in opt.method:
        for seed in opt.seed:train(key,seed)
