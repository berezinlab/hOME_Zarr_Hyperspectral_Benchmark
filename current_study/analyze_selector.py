"""Fit on declared calibration configurations; rank without validation timings."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import csv,hashlib,json,math,time
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from scipy.stats import spearmanr
import numcodecs
from selector_experiment import ROOT,OPS,CONFIGS,TRAIN,PROFILES,geometry,dump

def estimate(source,config):
    """Sample only raw input chunks; never open candidate stores or timing records."""
    codec=numcodecs.Blosc(cname='zstd',clevel=5,shuffle=1);volume=0;count=0;dense=0
    for level in range(config['depth']+1):
        a=source[:,::2**level,::2**level]
        chunks=tuple(min(n,c if i==0 else max(8,c//2**level)) for i,(n,c) in enumerate(zip(a.shape,config['chunks'])))
        grid=[math.ceil(n/c) for n,c in zip(a.shape,chunks)];number=math.prod(grid)
        ratios=[]
        for fraction in (0,.5,1):
            origin=[int((g-1)*fraction)*c for g,c in zip(grid,chunks)]
            key=tuple(slice(s,min(n,s+c)) for s,n,c in zip(origin,a.shape,chunks))
            pad=np.zeros(chunks,dtype='<f8');v=np.asarray(a[key]);pad[tuple(slice(n) for n in v.shape)]=v
            ratios.append(len(codec.encode(pad))/pad.nbytes)
        nominal=number*math.prod(chunks)*8;dense+=nominal;count+=number
        volume+=math.ceil(max(ratios)*1.25*nominal)+number*512+4096
    # Conservative planning quantity, not guaranteed peak allocation.
    memory=128*1024**2+8*source.nbytes+12*math.prod(config['chunks'])*8
    return {'storage_estimate':volume,'memory_estimate':memory,'build_features':[1,count,dense/1e6]}

def main():
    records=[json.loads(p.read_text()) for p in sorted((ROOT/'records').glob('*.json'))];assert len(records)==135
    table={(r['dataset'],r['configuration']['id']):r for r in records}
    train=[json.loads(p.read_text()) for p in sorted((ROOT/'calibration_replay/records').glob('*.json'))]
    assert len(train)==12
    st=time.perf_counter();estimates={}
    for name in ('Beef','Canola','Geo','Beef_reshape','IndianPine'):
        a=np.load(ROOT/'inputs'/f'{name}.npy',mmap_mode='r')
        for c in CONFIGS:estimates[name,c['id']]=estimate(a,c)
    sample_cost=time.perf_counter()-st
    coefficients={};predictions={};errors=[]
    for op in OPS:
        x=[];y=[]
        for r in train:
            name=r['dataset'];c=r['configuration'];shape=np.load(ROOT/'inputs'/f'{name}.npy',mmap_mode='r').shape
            x.append(geometry(shape,c,op)[0]);y.append(np.median([v['total_s'] for v in r['rows'] if v['operation']==op]))
        beta,_=nnls(np.asarray(x),np.asarray(y));coefficients[op]=beta.tolist()
        for r in records:
            shape=np.load(ROOT/'inputs'/f'{r["dataset"]}.npy',mmap_mode='r').shape
            predictions[r['dataset'],r['configuration']['id'],op]=max(1e-8,float(np.dot(geometry(shape,r['configuration'],op)[0],beta)))
    build_x=[estimates[r['dataset'],r['configuration']['id']]['build_features'] for r in train]
    build_beta,_=nnls(np.asarray(build_x),np.array([r['build_s'] for r in train]))
    validation=list(csv.DictReader((ROOT/'paired_validation.csv').open()))
    assert len(validation)==16200
    measured={}
    for r in records:
        for op in OPS:measured[r['dataset'],r['configuration']['id'],op]=np.median([float(v['total_s']) for v in validation if v['dataset']==r['dataset'] and v['configuration']==r['configuration']['id'] and v['operation']==op])
    for name in ('Beef','Canola','Geo','Beef_reshape','IndianPine'):
        candidates=[c for c in CONFIGS if c['id'] not in TRAIN]
        for op in OPS:
            actual=[measured[name,c['id'],op] for c in candidates];pred=[predictions[name,c['id'],op] for c in candidates]
            errors.append({'dataset':name,'operation':op,'mape':float(np.mean(np.abs(np.array(pred)-actual)/actual)),'spearman':float(spearmanr(actual,pred).statistic)})
    errors=[]
    for name in ('Beef','Canola','Geo','Beef_reshape','IndianPine'):
        candidates=[c for c in CONFIGS if c['id'] not in TRAIN]
        for op in OPS:
            actual=[measured[name,c['id'],op] for c in candidates];pred=[predictions[name,c['id'],op] for c in candidates]
            rho=float(spearmanr(actual,pred).statistic)
            errors.append({'dataset':name,'operation':op,'mape':float(np.mean(np.abs(np.array(pred)-actual)/actual)),'spearman':rho if np.isfinite(rho) else None})
    decisions=[];selection_start=time.perf_counter()
    for name in ('Beef','Canola','Geo','Beef_reshape','IndianPine'):
        a=np.load(ROOT/'inputs'/f'{name}.npy',mmap_mode='r');shape=a.shape
        for profile,weights in PROFILES.items():
            for horizon in (100,10000):
                for fraction in (.5,1.5):
                    storage=a.nbytes*fraction;memory=512*1024**2
                    feasible=lambda c:estimates[name,c['id']]['storage_estimate']<=storage and estimates[name,c['id']]['memory_estimate']<=memory
                    pool=[c for c in CONFIGS if c['id'] not in TRAIN]
                    predicted_feasible=[c for c in pool if feasible(c)]
                    actual_feasible=[c for c in pool if table[name,c['id']]['stored_bytes']<=storage and table[name,c['id']]['peak_rss_bytes']<=memory]
                    if not predicted_feasible or not actual_feasible:
                        decisions.append({'dataset':name,'profile':profile,'horizon':horizon,'budget_fraction':fraction,'status':'no feasible candidate','predicted_feasible_count':len(predicted_feasible),'measured_feasible_count':len(actual_feasible)});continue
                    predicted=lambda c:max(0,float(np.dot(estimates[name,c['id']]['build_features'],build_beta)))+horizon*sum(w*predictions[name,c['id'],op] for w,op in zip(weights,OPS))
                    actual=lambda c:table[name,c['id']]['build_s']+horizon*sum(w*measured[name,c['id'],op] for w,op in zip(weights,OPS))
                    rec=min(predicted_feasible,key=predicted);best=min(actual_feasible,key=actual)
                    default=next(c for c in pool if c['id']=='c4_d4')
                    geo=min(predicted_feasible,key=lambda c:(geometry(shape,c,'plane')[0][1],c['depth'],c['id']))
                    violated=rec not in actual_feasible
                    decisions.append({'dataset':name,'profile':profile,'horizon':horizon,'budget_fraction':fraction,'status':'selected','recommended':rec['id'],'best_tested_feasible':best['id'],'recommended_over_best':actual(rec)/actual(best),'fixed_default_over_best':actual(default)/actual(best) if default in actual_feasible else None,'geometry_over_best':actual(geo)/actual(best),'resource_violation':violated,'measured_total_s':actual(rec),'measured_runtime_per_operation_s':sum(w*measured[name,rec['id'],op] for w,op in zip(weights,OPS)),'measured_build_s':table[name,rec['id']]['build_s'],'stored_bytes':table[name,rec['id']]['stored_bytes'],'lifecycle_peak_rss_bytes':table[name,rec['id']]['peak_rss_bytes']})
    selector_time=time.perf_counter()-selection_start
    calibration_cost=json.loads((ROOT/'calibration_replay/cost.json').read_text())['full_calibration_wall_s']
    for d in decisions:
        if d['status']!='selected':continue
        name=d['dataset'];weights=PROFILES[d['profile']];a=np.load(ROOT/'inputs'/f'{name}.npy',mmap_mode='r')
        pool=[c for c in CONFIGS if c['id'] not in TRAIN and table[name,c['id']]['stored_bytes']<=a.nbytes*d['budget_fraction'] and table[name,c['id']]['peak_rss_bytes']<=512*1024**2]
        runtime=lambda c:sum(w*measured[name,c['id'],op] for w,op in zip(weights,OPS))
        runtime_best=min(pool,key=runtime);default=next(c for c in CONFIGS if c['id']=='c4_d4');rec=next(c for c in CONFIGS if c['id']==d['recommended'])
        d['best_tested_runtime_configuration']=runtime_best['id'];d['runtime_over_best']=runtime(rec)/runtime(runtime_best)
        d['deployment_total_with_calibration_s']=d['measured_total_s']+calibration_cost+sample_cost/5+selector_time/max(1,len(decisions))
        saving=runtime(default)-runtime(rec)
        overhead=calibration_cost+sample_cost/5+table[name,rec['id']]['build_s']-table[name,default['id']]['build_s']
        d['break_even_vs_fixed_operations']=math.ceil(max(0,overhead)/saving) if saving>0 else None
    result={'coefficients':coefficients,'build_coefficients':build_beta.tolist(),'prediction_errors':errors,'decisions':decisions,'compression_sampling_s_all_135':sample_cost,'ranking_s_all_profiles':selector_time,'calibration_full_wall_s':json.loads((ROOT/'calibration_replay/cost.json').read_text())['full_calibration_wall_s'],'calibration_build_s':sum(r['build_s'] for r in train),'calibration_timed_s':sum(v['total_s'] for r in train for v in r['rows']),'all_build_s':sum(r['build_s'] for r in records),'validation_scope':'Complete configurations held out; Geo and institutionally sourced Indian Pine held out entirely; Beef reshape is same-value control. All timings immediately warmed. Memory peaks include construction and validation, not task-specific allocation.'}
    dump(ROOT/'selector_results.json',result)
    rows=[v for r in records for v in r['rows']]
    with (ROOT/'raw_timings.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(json.dumps({'timings':len(rows),'decisions':len(decisions),'selected':sum(d['status']=='selected' for d in decisions),'violations':sum(d.get('resource_violation',False) for d in decisions)},indent=2))
if __name__=='__main__':main()
