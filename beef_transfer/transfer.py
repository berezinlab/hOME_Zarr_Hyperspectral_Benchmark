"""Frozen-model transfer evaluation. Run from this directory on macOS."""
import os,sys,json,hashlib,time,resource,random,gc,subprocess,statistics
from pathlib import Path
D=Path(__file__).resolve().parent
S=D.parent/'current_study'
P=D.parent/'pca/mac_code'
F=D.parent/'five_task'
sys.path[:0]=[str(S),str(P)]
from selector_experiment import OPS,geometry,requests,sam
from analyze_selector import estimate
import benchmark_pca as p
import numpy as np,zarr
from zarr.codecs import BytesCodec,BloscCodec
source=Path(os.environ.get('BEEF_ARRAY',D.parent/'ome-zarr-py-0.13.0/tests/Beef_canonical.npy'))
a=np.load(source,mmap_mode='r')
assert a.shape==(510,638,1514) and a.dtype==np.float64
cfg=json.loads((D/'protocol.json').read_text())
configs={i:dict(id=i,chunks=c,depth=d) for i,c,d in cfg['candidates']}
def save(n,obj):
    (D/n).write_text(json.dumps(obj,indent=2,allow_nan=False))
def digest(arr):return hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()
def store(i):return D/'stores'/i
def lock():
    m=json.loads((S/'selector_results.json').read_text())
    f=json.loads((F/'locked_predictions.json').read_text())
    profiles=json.loads((F/'protocol.json').read_text())['workloads']
    start=time.perf_counter(); ranking={}
    for i,c in configs.items():
        e=estimate(a,c)
        base=float(np.dot(e['build_features'],m['build_coefficients']))
        terms=[max(1e-8,float(np.dot(geometry(a.shape,c,op)[0],m['coefficients'][op]))) for op in OPS]
        terms.append(float(np.dot([1,geometry(a.shape,c,'sam')[0][1]],f['beta'])))
        ranking[i]=dict(estimated_bytes=e['storage_estimate'],estimated_rss=max(e['memory_estimate'],f['memory_floor']),build_s=base,tasks_s=terms,total_s={w:base+np.dot(counts,terms) for w,counts in profiles.items()})
    choices={}
    for cap in cfg['memory_GiB']:
        eligible=[i for i,r in ranking.items() if r['estimated_bytes']<=1.5*a.nbytes and r['estimated_rss']<=cap*2**30]
        choices[cap]={w:min(eligible,key=lambda i:ranking[i]['total_s'][w]) if eligible else None for w in profiles}
    save('predictions.json',dict(ranking=ranking,choices=choices,selection_s=time.perf_counter()-start))
def build(i):
    c=configs[i];out=store(i); start=time.perf_counter()
    g=zarr.open_group(str(out),mode='w-',zarr_format=3)
    datasets=[]
    for level in range(c['depth']+1):
        s=2**level;v=a[:,::s,::s]
        chunks=tuple(min(n,k if axis==0 else max(8,k//s)) for axis,(n,k) in enumerate(zip(v.shape,c['chunks'])))
        ar=g.create_array(str(level),shape=v.shape,dtype='<f8',chunks=chunks,dimension_names=('c','y','x'),serializer=BytesCodec(endian='little'),compressors=[BloscCodec(cname='zstd',clevel=5,shuffle='shuffle',typesize=8)])
        for y in range(0,v.shape[1],chunks[1]):ar[:,y:y+chunks[1],:]=v[:,y:y+chunks[1],:]
        datasets.append(dict(path=str(level),coordinateTransformations=[dict(type='scale',scale=[1,s,s])]))
    g.attrs['ome']=dict(version='0.5',multiscales=[dict(axes=[dict(name='c',type='channel'),dict(name='y',type='space'),dict(name='x',type='space')],datasets=datasets)])
    elapsed=time.perf_counter()-start
    for level in range(c['depth']+1):
        ar=g[str(level)];s=2**level;v=a[:,::s,::s]
        for y in range(0,v.shape[1],ar.chunks[1]):assert np.array_equal(ar[:,y:y+ar.chunks[1]],v[:,y:y+ar.chunks[1]])
    save('build_'+i+'.json',dict(build_s=elapsed,bytes=sum(f.stat().st_size for f in out.rglob('*') if f.is_file()),peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,all_levels_exact=True))
def bench(i,op,repeat):
    c=configs[i];g=zarr.open_group(str(store(i)),mode='r')
    level,keys=requests(a.shape,op,c['depth']);ar=g[str(level)];ref=np.array(a[:,0,0])
    def run():
        if op=='pca':
            times,model,images=p.measure(dict(path=str(store(i)),backend='zarr'))
            return times['total_s'],[model.explained_variance_,images]
        start=time.perf_counter();v=[ar[key] for key in keys]
        if op=='sam':v=[sam(v[0],ref)]
        return time.perf_counter()-start,v
    warm,values=run();del values;gc.collect()
    elapsed,values=run()
    save(f'obs_{repeat}_{i}_{op}.json',dict(id=i,op=op,block=repeat,warm_s=warm,total_s=elapsed,peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,output_hashes=[digest(x) for x in values]))
if __name__=='__main__':
    if len(sys.argv)>1:
        if sys.argv[1]=='build':build(sys.argv[2])
        else:bench(*sys.argv[2:])
    else:
        lock();save('environment.json',p.environment())
        rng=random.Random(cfg['seed']);ids=list(configs);rng.shuffle(ids)
        def call(*args):
            print(args,flush=True);subprocess.run([sys.executable,__file__,*args],check=True)
        for i in ids:call('build',i)
        for block in range(cfg['blocks']):
            schedule=[(i,op) for i in configs for op in [*OPS,'pca']];rng.shuffle(schedule)
            for i,op in schedule:call('bench',i,op,str(block+1))
