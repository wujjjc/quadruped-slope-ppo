"""Replay B/MI examples in ideal torque coordinates at each physics substep.
Use the exact per-substep inverse Jacobian, not the logged mean torque.
This is an algebraic check, not an independent engine or actuator model.
"""
import ctypes, os, subprocess, sys, tempfile, json
from pathlib import Path
import simulator as sim
from evaluate import OUT,ROOT,CFG,T,load,rollout,get_domain,np

def main():
    original=sim._fn
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        fn=Path(tmp)/'torque_check.so'
        subprocess.run([os.getenv('CXX','c++'),'-DTORQUE_REPLAY','-std=c++17','-O3',
            '-ffp-contract=off','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared',
            str(ROOT/'dynamics.cpp'),'-o',str(fn)],check=True)
        alt=ctypes.CDLL(str(fn)).step
        alt.restype=None
        alt.argtypes=original.argtypes
        try:
            for m in ('B','MI'):
                net=load(m,CFG['seeds'][0])
                for scene in T['scenes']:
                    domain=get_domain(scene)
                    sim._fn=original
                    base=rollout(net,m,domain)['s']
                    sim._fn=alt
                    replay=rollout(net,m,domain)['s']
                    diff=np.max(np.abs(base[:,:,:12]-replay[:,:,:12]))
                    assert diff<1e-4 and not replay[:,:,23].any(),(m,scene,diff)
                    rows.append(dict(method=m,scene=scene,episodes=len(domain),max_body_error=float(diff)))
        finally:
            sim._fn=original
    (OUT/'torque_check.json').write_text(json.dumps(rows,indent=2))
    print('PASS',sum(x['episodes'] for x in rows),'paired runs, max abs body error',max(x['max_body_error'] for x in rows))
if __name__=='__main__':main()
