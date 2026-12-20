"""One closed-loop episode using the saved JIT; compare to row MI/17/grade/0."""
from evaluate import *
class Wrapper:
    def __init__(self):self.act=torch.jit.load(str(ROOT/'policies'/'final.jit'),map_location='cpu').eval()
if __name__=='__main__':
    scene='grade';k=CFG['seeds'][0]
    track=rollout(Wrapper(),'MI',get_domain(scene)[:1].copy())
    vals=metrics(track,0,scene)
    with (OUT/'episodes.csv').open() as f:
        saved=next(r for r in csv.DictReader(f) if (r['method'],r['seed'],r['scene'],r['episode'])==('MI',str(k),scene,'0'))
    for v in ['v_rmse','tilt_deg','height_mm','distance','fail']:
        print(v,vals[v], 'reference',saved[v]);assert abs(vals[v]-float(saved[v]))<.001
    print('PASS')
