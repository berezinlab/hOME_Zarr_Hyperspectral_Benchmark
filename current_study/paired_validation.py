"""Fresh globally randomized paired blocks over all built validation controls."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import csv,hashlib,itertools,json,random,time
import numpy as np
import numcodecs,zarr
from selector_experiment import ROOT,CONFIGS,OPS,requests,sam,sha,dump
zarr.config.set({'async.concurrency':4,'threading.max_workers':4});numcodecs.blosc.set_nthreads(1)
names=['Beef','Canola','Geo','Beef_reshape','IndianPine']
sources={n:np.load(ROOT/'inputs'/f'{n}.npy',mmap_mode='r') for n in names}
arrays={(n,c['id'],l):zarr.open_array(str(ROOT/'stores'/n/c['id']/str(l)),mode='r') for n in names for c in CONFIGS for l in range(c['depth']+1)}
keys=list(itertools.product(names,range(len(CONFIGS)),OPS));rng=random.Random(20261125)
start=time.perf_counter();count=0
with (ROOT/'paired_validation.csv').open('x',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['dataset','configuration','block','operation','retrieval_s','compute_s','total_s','output_sha256']);w.writeheader()
    for b in range(20):
        order=keys.copy();rng.shuffle(order)
        for name,ci,op in order:
            c=CONFIGS[ci];source=sources[name];level,selections=requests(source.shape,op,c['depth']);a=arrays[name,c['id'],level]
            for key in selections:a[key]
            st=time.perf_counter();v=[np.asarray(a[key]) for key in selections];read=time.perf_counter()-st
            st=time.perf_counter();angles=sam(v[0],source[:,0,0]) if op=='sam' else None;compute=time.perf_counter()-st if op=='sam' else 0.
            for value,key in zip(v,selections):assert sha(value)==sha(source[:,::2**level,::2**level][key])
            if angles is not None:assert np.allclose(angles,sam(np.asarray(source),source[:,0,0]),atol=1e-7,equal_nan=True)
            w.writerow({'dataset':name,'configuration':c['id'],'block':b,'operation':op,'retrieval_s':read,'compute_s':compute,'total_s':read+compute,'output_sha256':hashlib.sha256(''.join(sha(x) for x in v).encode()).hexdigest()});count+=1
        f.flush();print(f'Paired validation block {b+1}/20 complete',flush=True)
dump(ROOT/'paired_validation_cost.json',{'wall_s':time.perf_counter()-start,'verified_outputs':count,'blocks':20,'seed':20261125,'design':'All dataset-configuration-operation calls randomly permuted within each block; immediate identical warm read; hash checks outside timing'})
