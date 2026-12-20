"""Launch independent processes, one per method (default serial)."""
import subprocess,sys,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from simulator import CFG,ROOT
def job(variant):
    with (ROOT/'logs'/(variant+'_progress.txt')).open('w') as out:
        subprocess.run([sys.executable,'-u',str(ROOT/'train.py'),'--method',variant],check=True,stdout=out)
if __name__=='__main__':
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    (ROOT/'logs').mkdir(exist_ok=True)
    with ThreadPoolExecutor(int(os.environ.get('JOBS','1'))) as pool:list(pool.map(job,CFG['variants']))
