"""Run the frozen worker grid from separately prepared, verified CYX float64 inputs."""
import argparse,hashlib,json,os,platform,random,subprocess,sys,time
import numpy as np
from selector_experiment import ROOT,CONFIGS,SEED
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');args=p.parse_args()
    if not args.run:p.error('Use --run in a fresh working copy with inputs/*.npy prepared. Existing records/stores are never overwritten.')
    if (ROOT/'records').exists() or (ROOT/'stores').exists() or (ROOT/'calibration_replay').exists():p.error('Use a fresh copy without records, stores, or calibration_replay')
    manifest={m['dataset']:m for m in json.loads((ROOT/'subset_manifest.json').read_text())}
    for name in ['Beef','Canola','Geo','Beef_reshape','IndianPine']:
        a=np.load(ROOT/'inputs'/f'{name}.npy',mmap_mode='r');assert a.ndim==3 and a.dtype==np.float64 and a.shape[0]==64
        assert hashlib.sha256(a.tobytes()).hexdigest()==manifest[name]['contiguous_values_sha256'],name
    import zarr,numcodecs
    (ROOT/'rerun_environment.json').write_text(json.dumps({'platform':platform.platform(),'python':sys.version,'numpy':np.__version__,'zarr':zarr.__version__,'numcodecs':numcodecs.__version__,'numerical_thread_environment':{k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']},'worker_Zarr_concurrency':4,'worker_Blosc_threads':1,'source_extraction_timed':False},indent=2)+'\n')
    (ROOT/'records').mkdir();schedule=[(n,c) for n in ['Beef','Canola','Geo','Beef_reshape','IndianPine'] for c in CONFIGS];random.Random(SEED).shuffle(schedule)
    start=time.perf_counter()
    for n,c in schedule:subprocess.run([sys.executable,str(ROOT/'selector_experiment.py'),'--worker',c['id'],'--dataset',n],check=True)
    for file in ['calibrate.py','paired_validation.py','analyze_selector.py','validate_and_summarize.py']:subprocess.run([sys.executable,str(ROOT/file)],check=True)
    print(json.dumps({'elapsed_s':time.perf_counter()-start,'note':'Portable runner uses a combined randomized construction schedule; exact original construction schedule is recorded by the two frozen original drivers. Primary paired validation schedule remains unchanged.'}))
