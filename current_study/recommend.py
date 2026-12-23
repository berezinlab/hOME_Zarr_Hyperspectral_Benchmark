"""Recommend one finite candidate without constructing or timing validation candidates."""
import argparse,json,time
import numpy as np
from analyze_selector import estimate
from selector_experiment import CONFIGS,OPS,PROFILES,ROOT,TRAIN,geometry
def recommend(a,model,weights,horizon,storage,memory):
    st=time.perf_counter();rank=[]
    for config in CONFIGS:
        if config['id'] in TRAIN:continue
        e=estimate(a,config)
        if e['storage_estimate']>storage or e['memory_estimate']>memory:continue
        preparation=max(0,float(np.dot(e['build_features'],model['build_coefficients'])))
        operation=sum(w*max(1e-8,float(np.dot(geometry(a.shape,config,op)[0],model['coefficients'][op]))) for w,op in zip(weights,OPS))
        rank.append({'configuration':config,'estimated_storage_bytes':e['storage_estimate'],'estimated_memory_bytes':e['memory_estimate'],'predicted_total_s':preparation+horizon*operation,'predicted_preparation_s':preparation,'predicted_operation_s':operation})
    rank.sort(key=lambda r:r['predicted_total_s'])
    return {'recommended':rank[0] if rank else None,'ranking':rank,'estimation_and_selection_s':time.perf_counter()-st,'scope':'Local float64 pilot; best predicted member of the declared held-out finite set; estimates may violate measured limits'}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True);p.add_argument('--model',default=str(ROOT/'selector_results.json'));p.add_argument('--profile',choices=PROFILES,default='mixed');p.add_argument('--horizon',type=int,default=10000);p.add_argument('--storage-bytes',type=int,required=True);p.add_argument('--memory-bytes',type=int,required=True);p.add_argument('--output',required=True);args=p.parse_args()
    a=np.load(args.input,mmap_mode='r');assert a.dtype==np.float64 and a.ndim==3
    result=recommend(a,json.load(open(args.model)),PROFILES[args.profile],args.horizon,args.storage_bytes,args.memory_bytes)
    with open(args.output,'x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result['recommended'],indent=2))
