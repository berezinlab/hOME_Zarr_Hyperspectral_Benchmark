"""Prespecified local pilot: empirical calibration and held-out configuration selection."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,hashlib,itertools,json,math,platform,random,resource,subprocess,sys,time
from pathlib import Path
import numpy as np
import numcodecs,zarr,psutil
from scipy.optimize import nnls
from scipy.stats import spearmanr
from zarr.codecs import BloscCodec,BytesCodec
ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/'ome-zarr-py-0.13.0/tests'
SEED=20261123
OPS=['overview','region','plane','scroll','spectra','sam']
CHUNKS=list(itertools.product([8,32,64],[(32,64),(64,32),(64,64)]))
CONFIGS=[{'id':f'c{i}_d{d}','layout':i,'depth':d,'chunks':[c,*s]} for i,(c,s) in enumerate(CHUNKS) for d in (0,2,4)]
TRAIN={f'c{i}_d{d}' for i in (0,4,8) for d in (0,2)}
PROFILES={'display':[.4,.3,.1,.15,.04,.01], 'spectral':[.02,.03,.1,.1,.65,.1], 'analysis':[.01,.01,.01,.02,.05,.9], 'mixed':[1/6]*6}
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def sam(x,ref):
    dot=np.sum(x*ref[:,None,None],axis=0);norm=np.sqrt(np.sum(x*x,axis=0))*np.linalg.norm(ref)
    good=np.isfinite(x).all(axis=0)&np.isfinite(ref).all()&(norm>0)
    out=np.full(x.shape[1:],np.nan);out[good]=np.arccos(np.clip(dot[good]/norm[good],-1,1));return out
def requests(shape,op,depth):
    c,h,w=shape
    wanted=4 if op=='overview' else (2 if op=='region' else 0)
    level=min(depth,wanted);scale=2**level;step=2**(wanted-level)
    if op=='overview':keys=[(0,slice(0,math.ceil(h/scale),step),slice(0,math.ceil(w/scale),step))]
    elif op=='region':keys=[(c//2,slice(16//scale,112//scale,step),slice(32//scale,224//scale,step))]
    elif op=='plane':keys=[(v,slice(None),slice(None)) for v in (0,c-1)]
    elif op=='scroll':keys=[(v,slice(None),slice(None)) for v in range(8)]
    elif op=='spectra':keys=[(slice(None),31,63),(slice(None),slice(31,41),slice(63,73)),(slice(None),slice(31,51),slice(63,83))]
    else:keys=[(slice(None),slice(None),slice(None))]
    return level,keys
def geometry(shape,config,op):
    level,keys=requests(shape,op,config['depth']);s=2**level
    dims=(shape[0],math.ceil(shape[1]/s),math.ceil(shape[2]/s))
    chunks=tuple(min(n,max(8,c//s) if ax else c) for ax,(c,n) in enumerate(zip(config['chunks'],dims)))
    count=0;output=0
    for key in keys:
        counts=[];size=1
        for k,n,c in zip(key,dims,chunks):
            indices=range(*k.indices(n)) if isinstance(k,slice) else [k]
            counts.append(len({v//c for v in indices}));size*=len(indices)
        count+=math.prod(counts);output+=size*8
    return [1.,count,count*math.prod(chunks)*8/1e6,output/1e6],chunks
def worker(config,name,blocks):
    source=np.load(ROOT/'inputs'/f'{name}.npy',mmap_mode='r');shape=source.shape
    out=ROOT/'stores'/name/config['id'];out.mkdir(parents=True,exist_ok=False)
    arrays={};start=time.perf_counter()
    for level in range(config['depth']+1):
        s=2**level;v=source[:,::s,::s];_,chunks=geometry(shape,{**config,'depth':level},'sam')
        chunks=(min(config['chunks'][0],v.shape[0]),min(v.shape[1],max(8,config['chunks'][1]//s)),min(v.shape[2],max(8,config['chunks'][2]//s)))
        a=zarr.create_array(str(out/str(level)),data=np.asarray(v),chunks=chunks,zarr_format=3,dimension_names=('c','y','x'),serializer=BytesCodec(endian='little'),compressors=[BloscCodec(cname='zstd',clevel=5,shuffle='shuffle',typesize=8)])
        arrays[level]=a
    # NGFF 0.5 with exact sample-coordinate scale, zero translation.
    metadata={'ome':{'version':'0.5','multiscales':[{'axes':[{'name':'c','type':'channel'},{'name':'y','type':'space'},{'name':'x','type':'space'}], 'datasets':[{'path':str(l),'coordinateTransformations':[{'type':'scale','scale':[1,2**l,2**l]}]} for l in arrays]}]}}
    (out/'zarr.json').write_text(json.dumps({'zarr_format':3,'node_type':'group','attributes':metadata}))
    build=time.perf_counter()-start
    fullcheck=0
    for level,a in arrays.items():
        assert sha(a[:])==sha(source[:,::2**level,::2**level]);fullcheck+=a.size
    ref=np.asarray(source[:,0,0]);reference=sam(np.asarray(source),ref)
    # Independent normalized-dot reference uses einsum and a distinct norm expression.
    norms=np.linalg.norm(source,axis=0);den=norms*np.linalg.norm(ref)
    with np.errstate(invalid='ignore',divide='ignore'):ind=np.arccos(np.clip(np.einsum('cyx,c->yx',source,ref)/den,-1,1))
    ind[~np.isfinite(source).all(axis=0)|(den==0)]=np.nan
    assert np.allclose(reference,ind,atol=1e-7,equal_nan=True)
    rows=[];rng=random.Random(SEED)
    for b in range(blocks):
        order=OPS.copy();rng.shuffle(order)
        for op in order:
            level,keys=requests(shape,op,config['depth'])
            # Immediate identical warm selection, no retained decoded array cache.
            for key in keys:arrays[level][key]
            st=time.perf_counter();values=[np.asarray(arrays[level][key]) for key in keys];retrieval=time.perf_counter()-st
            st=time.perf_counter();result=sam(values[0],ref) if op=='sam' else None;compute=time.perf_counter()-st if op=='sam' else 0.
            base=source[:,::2**level,::2**level]
            for val,key in zip(values,keys):assert sha(val)==sha(base[key])
            if result is not None:assert np.allclose(result,reference,atol=1e-7,equal_nan=True)
            rows.append({'dataset':name,'configuration':config['id'],'block':b,'operation':op,'retrieval_s':retrieval,'compute_s':compute,'total_s':retrieval+compute,'output_sha256':hashlib.sha256(''.join(sha(v) for v in values).encode()).hexdigest()})
    return {'dataset':name,'configuration':config,'build_s':build,'stored_bytes':sum(p.stat().st_size for p in out.rglob('*') if p.is_file()),'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'full_equality_values':fullcheck,'rows':rows}
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker');parser.add_argument('--dataset');parser.add_argument('--blocks',type=int,default=20);args=parser.parse_args()
    zarr.config.set({'async.concurrency':4,'threading.max_workers':4});numcodecs.blosc.set_nthreads(1)
    if args.worker:
        result=worker(next(c for c in CONFIGS if c['id']==args.worker),args.dataset,args.blocks);dump(ROOT/'records'/f'{args.dataset}_{args.worker}.json',result);return
    (ROOT/'inputs').mkdir(exist_ok=False);(ROOT/'records').mkdir();
    protocol={'seed':SEED,'blocks':args.blocks,'configs':CONFIGS,'calibration_datasets':['Beef','Canola'],'calibration_configurations':sorted(TRAIN),'validation_datasets':['Geo'],'configuration_holdout':'All remaining complete configurations; no timing-repeat split','profiles':PROFILES,'horizons':[100,10000],'storage_budgets_logical_multiples':[.5,1.5],'memory_budget_bytes':512*1024**2,'scope':'Prespecified pilot on first 64 bands and 128x256 origin subcubes; same-value reshape is geometry control, not independent sample','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'environment':{'platform':platform.platform(),'python':sys.version,'zarr':zarr.__version__,'numpy':np.__version__,'concurrency':4,'blosc_threads':1},'downsampling':'zero-origin spatial stride 2, ceil sizes; bands unchanged; each lower-level spatial chunk max(8,base//2**level) clipped to level shape','cache':'immediately warmed; no decoded application cache; OS caches uncontrolled','analytical_task':'SAM radians, source pixel[:,0,0] reference, zero or nonfinite spectra -> NaN, clipped dot/norm','fixed_default':'c4_d2','geometry_only':'min nominal full-plane chunk intersections among measured-feasible candidates, then lowest depth and ID'}
    dump(ROOT/'protocol.json',protocol)
    for name,store in [('Beef','Beef_fixed.ome.zarr'),('Canola','canola.ome.zarr'),('Geo','Geo.ome.zarr')]:
        a=zarr.open_group(str(DATA/store),mode='r')['0'];v=np.asarray(a[:64,:128,:256]);np.save(ROOT/'inputs'/f'{name}.npy',v)
        if name=='Beef':np.save(ROOT/'inputs/Beef_reshape.npy',v.reshape(64,64,512))
    # Controlled geometry keeps values and dtype identical but changes neighborhoods.
    names=['Beef','Canola','Geo','Beef_reshape'];schedule=list(itertools.product(names,CONFIGS));random.Random(SEED).shuffle(schedule)
    for n,(name,config) in enumerate(schedule):
        subprocess.run([sys.executable,__file__,'--worker',config['id'],'--dataset',name,'--blocks',str(args.blocks)],check=True)
        print(f'{n+1}/{len(schedule)} {name} {config["id"]}',flush=True)
    print('MEASUREMENTS COMPLETE',flush=True)
if __name__=='__main__':main()
