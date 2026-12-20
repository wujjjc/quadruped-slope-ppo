"""Batched CPU single rigid body model. Uses numpy for scenario generation only."""
from pathlib import Path
import os,json,ctypes,subprocess,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'configs/experiment.json').read_text())
C=CFG['sim']; D=CFG['dr']; T=CFG['test']; P=CFG['ppo']
lib=ROOT/'_dynamics.so'
def build():
    if not lib.exists() or lib.stat().st_mtime<(ROOT/'dynamics.cpp').stat().st_mtime:
        dest=str(lib)+'.'+str(os.getpid())
        subprocess.run([os.getenv('CXX','c++'),'-std=c++17','-O3','-ffp-contract=off','-fPIC',
                         '-dynamiclib' if sys.platform=='darwin' else '-shared',str(ROOT/'dynamics.cpp'),'-o',dest],check=True)
        os.replace(dest,lib)
build()
_fn=ctypes.CDLL(str(lib)).step
_fn.restype=None
arr=lambda dtype:np.ctypeslib.ndpointer(dtype=dtype,flags='C_CONTIGUOUS')
_fn.argtypes=[ctypes.c_int,ctypes.c_int]+[arr('float64')]*3+[arr('float32')]*3+[arr('float64'),ctypes.c_int]
def parameters(variant):
    r=CFG['reward']; v=CFG['variants'][variant]
    return np.array([C['dt'],C['substeps'],C['support'],C['mass'],C['height'],C['half_length'],C['half_width'],
        C['gravity'],*C['inertia'],*C['servo'],C['placement'],C['integral_gain']*int(v['integral']),
        C['leak'],C['i_max'],*C['force_scale'],C['normal_max'],C['tilt_limit'],C['yaw_limit'],C['z_min'],C['z_max'],
        *[r[k] for k in ['speed','width','side','tilt','height','omega','action']],v['slew'],r['fail'],C['limb']],np.float64)
def scenarios(rng,n,f=1.,scene=None):
    a=np.zeros((n,12)); u=lambda lo,hi:rng.uniform(lo,hi,n)
    for j,key in enumerate(['mass','mu','gain','drag']):a[:,j]=u(*D[key])
    a[:,11]=rng.choice([-1,1],n)
    if scene is None:
        a[:,4]=np.deg2rad(u(-1,1)*D['slope_deg']*f)
        a[:,5]=u(-1,1)*D['push_N']*f
        cap=D['low_cap']+f*(D['high_cap']-D['low_cap'])
        a[:,6]=u(D['cmd_min'],cap);a[:,7]=u(D['cmd_min'],cap)
        a[:,8]=rng.integers(65,145,n);a[:,9]=rng.integers(55,160,n)
    else:
        assert scene in T['scenes']
        a[:,6]=a[:,7]=u(*T['command']);a[:,8]=a[:,9]=T['event']
        if scene=='grade':a[:,4]=np.deg2rad(u(*T['grade_deg']))
        if scene=='push':a[:,5]=-u(*T['shock_N'])
        if scene=='step':a[:,6:8]=T['step_cmd']
    a[:,10]=a[:,9]+D['push_steps']
    return a
class Sim:
    def __init__(self,variant,domain):
        self.domain=np.ascontiguousarray(domain,dtype='float64');n=len(domain)
        assert self.domain.shape==(n,12)
        self.par=parameters(variant);assert self.par.size==43
        self.s=np.zeros((n,28));self.s[:,2]=C['height']
        self.obs=np.zeros((n,21),'f');self.rew=np.zeros(n,'f');self.diag=np.zeros((n,26))
        self.t=0;self.action=np.zeros((n,6),'f')
    def observe(self):
        _fn(len(self.s),self.t,self.par,self.domain,self.s,self.action,self.obs,self.rew,self.diag,0)
        return self.obs
    def step(self,action):
        assert action.shape==self.action.shape
        self.action[:]=action
        _fn(len(self.s),self.t,self.par,self.domain,self.s,self.action,self.obs,self.rew,self.diag,1)
        self.t+=1
        return self.rew
