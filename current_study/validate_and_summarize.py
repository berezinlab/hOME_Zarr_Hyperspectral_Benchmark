"""Audit split integrity, estimates, uncertainty and preparation accounting."""
import csv,hashlib,json,math,re,sys,time
from pathlib import Path
import numpy as np
from selector_experiment import ROOT,CONFIGS,TRAIN,PROFILES,OPS,sam,dump

def main():
    result=json.loads((ROOT/'selector_results.json').read_text())
    rows=list(csv.DictReader((ROOT/'paired_validation.csv').open()))
    groups={}
    for r in rows:
        g=groups.setdefault((r['dataset'],r['configuration'],r['operation']),{})
        assert int(r['block']) not in g;g[int(r['block'])]=float(r['total_s'])
    assert len(groups)==810 and all(set(g)==set(range(20)) for g in groups.values())
    assert len(rows)==16200
    calibration=[json.loads(p.read_text()) for p in (ROOT/'calibration_replay/records').glob('*.json')]
    assert len(calibration)==12 and all(r['dataset'] in ('Beef','Canola') and r['configuration']['id'] in TRAIN for r in calibration)
    fixture=np.array([[[1.,0.,0.,np.nan]],[[0.,1.,0.,1.]]])
    out=sam(fixture,np.array([1.,0.]));assert np.allclose(out[0,:2],[0,np.pi/2]) and np.isnan(out[0,2:]).all()
    boot=np.random.default_rng(20261126).integers(0,20,(2000,20))
    def times(name,cid,weights):
        values=np.array([[groups[name,cid,op][b] for b in range(20)] for op in OPS])
        return np.sum(np.median(values[:,boot],axis=2)*np.array(weights)[:,None],axis=0)
    for d in result['decisions']:
        if d['status']!='selected':continue
        assert d['recommended'] not in TRAIN
        numerator=times(d['dataset'],d['recommended'],PROFILES[d['profile']])
        denominator=times(d['dataset'],d['best_tested_runtime_configuration'],PROFILES[d['profile']])
        d['runtime_ratio_pointwise_ci95']=np.quantile(numerator/denominator,[.025,.975]).tolist()
    selected=[d for d in result['decisions'] if d['status']=='selected']
    summaries=[]
    for name in ('Beef','Canola','Geo','Beef_reshape','IndianPine'):
        group=[d for d in selected if d['dataset']==name];ratios=[d['runtime_over_best'] for d in group]
        summaries.append({'dataset':name,'cases':len(group),'median_runtime_ratio':float(np.median(ratios)) if ratios else None,'worst_runtime_ratio':max(ratios) if ratios else None,'violations':sum(d['resource_violation'] for d in group)})
    result['recommendation_summary']=summaries
    result['worst_case']=max(selected,key=lambda d:d['runtime_over_best']) if selected else None
    dump(ROOT/'selector_results.json',result)
    records=[json.loads(p.read_text()) for p in (ROOT/'records').glob('*.json')]
    compression=[]
    from analyze_selector import estimate
    for r in records:
        source=np.load(ROOT/'inputs'/f'{r["dataset"]}.npy',mmap_mode='r');estimated=estimate(source,r['configuration'])
        compression.append({'dataset':r['dataset'],'configuration':r['configuration']['id'],'estimated_bytes':estimated['storage_estimate'],'measured_bytes':r['stored_bytes'],'absolute_relative_error':abs(estimated['storage_estimate']-r['stored_bytes'])/r['stored_bytes'],'estimated_memory_bytes':estimated['memory_estimate'],'observed_lifecycle_peak_bytes':r['peak_rss_bytes']})
    dump(ROOT/'resource_estimates.json',compression)
    report={'paired_validation_outputs':16200,'configuration_build_controls':135,'calibration_replay_outputs':1440,'calibration_configs':12,'heldout_complete_configurations_per_dataset':21,'training_datasets':['Beef','Canola'],'heldout_datasets':['Geo','IndianPine'],'geometry_control_is_not_independent_replication':True,'sampled_resource_estimates_are_not_guarantees':True,'SAM_edge_fixture_passed':True,'configuration_and_dataset_split_checks_passed':True,'recommended_limit_violations':sum(d['resource_violation'] for d in selected),'no_feasible_recommendation_cases':len(result['decisions'])-len(selected),'calibration_full_wall_s':result['calibration_full_wall_s'],'interpretation':'Conditional paired technical-repeat intervals with recommendation and best tested comparator fixed; not independent-scene inference or simultaneous intervals'}
    dump(ROOT/'validation_report.json',report)
    print(json.dumps({'validation':report,'recommendation_summary':summaries,'worst_case':result['worst_case']},indent=2))
if __name__=='__main__':main()
