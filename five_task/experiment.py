from pathlib import Path
import csv, gc, json, random, subprocess, sys, time, statistics
from collections import defaultdict
D=Path(__file__).resolve().parent
S=D.parent/'current_study'
P=D.parent/'pca/mac_code'
sys.path[:0]=[str(S),str(P)]
import benchmark_pca as p
from selector_experiment import CONFIGS, OPS, geometry
from analyze_selector import estimate
from scipy.optimize import nnls
import numpy as np
cfg=json.loads((D/'protocol.json').read_text())
source=S/'inputs/IndianPine.npy'
a=np.load(source,mmap_mode='r')
def save(name,obj):
    (D/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
def cond(c):
    return dict(id=c['id'],backend='zarr',path=str(S/'stores/IndianPine'/c['id']))
def bench(cs,label):
    rng=random.Random(cfg['seed']); rows=[]; mem=[]
    supervisor=subprocess.Popen([sys.executable,str(P/'benchmark_pca.py'),'--memory-supervisor'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    for block in range(cfg['blocks']):
        order=cs.copy();rng.shuffle(order)
        for c in order:
            k=cond(c); p.discard_run(k,3)
            times,model,images=p.measure(k)
            assert abs(model.explained_variance_ratio_.sum()-0.9914541354387651)<1e-10
            rows.append(dict(block=block+1,id=c['id'],**times))
            del model,images
            gc.collect()
        p.write_csv(D/(label+'_time.csv'),rows)
    for rep in range(3):
        order=cs.copy();rng.shuffle(order)
        for c in order:
            k=cond(c);p.discard_run(k,3)
            supervisor.stdin.write(json.dumps(dict(condition=k,components=3))+'\n');supervisor.stdin.flush()
            mem.append(dict(repeat=rep+1,**json.loads(supervisor.stdout.readline())))
        p.write_csv(D/(label+'_memory.csv'),mem)
    supervisor.stdin.close();assert supervisor.wait()==0
    return rows,mem
def features(c):
    return [1,geometry(a.shape,c,'sam')[0][1]]
def median_time(rows,c):
    return statistics.median(r['total_s'] for r in rows if r['id']==c['id'])
if __name__=='__main__':
    save('environment.json',p.environment())
    train=[c for c in CONFIGS if c['layout'] in cfg['calibration_layouts'] and c['depth']==0]
    test=[c for c in CONFIGS if c['layout'] in cfg['validation_layouts']]
    fixed=next(c for c in CONFIGS if c['id']==cfg['baseline'])
    records={c['id']:json.loads((S/'records'/('IndianPine_'+c['id']+'.json')).read_text()) for c in CONFIGS}
    for c in train+test+[fixed]:
        np.testing.assert_array_equal(p.open_reader(cond(c))[:],a)
    t=time.perf_counter(); rows,mem=bench(train,'calibration')
    beta,_=nnls([features(c) for c in train],[median_time(rows,c) for c in train])
    cal=time.perf_counter()-t+sum(records[c['id']]['build_s'] for c in train)
    floor=max(r['peak_lifetime_rss_bytes'] for r in mem)
    model=json.loads((S/'selector_results.json').read_text())
    decisions=[]
    for workload,counts in cfg['workloads'].items():
        for method in ['original','PCA-aware']:
            t=time.perf_counter(); ranks={}
            for c in test:
                e=estimate(a,c)
                if e['storage_estimate']>1.5*a.nbytes or max(e['memory_estimate'],floor)>512*2**20:continue
                total=np.dot(e['build_features'],model['build_coefficients'])
                for op,n in zip(OPS,counts):
                    total+=n*max(1e-8,np.dot(geometry(a.shape,c,op)[0],model['coefficients'][op]))
                if method=='PCA-aware':total+=counts[-1]*np.dot(features(c),beta)
                ranks[c['id']]=float(total)
            decisions.append(dict(workload=workload,method=method,choice=min(ranks,key=ranks.get),ranking=ranks,selection_s=time.perf_counter()-t))
    save('locked_predictions.json',dict(beta=beta.tolist(),pca_calibration_s=cal,memory_floor=floor,decisions=decisions))
    bench(test+[fixed],'validation')
