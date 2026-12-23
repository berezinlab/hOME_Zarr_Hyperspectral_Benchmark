from experiment import *
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
locked=json.loads((D/'locked_predictions.json').read_text())
model=json.loads((S/'selector_results.json').read_text())
train=[json.loads(path.read_text()) for path in sorted((S/'calibration_replay/records').glob('*.json'))]
x=defaultdict(list);y=defaultdict(list)
for r in train:
    c=r['configuration']
    shape=(64,128,256)
    for op in OPS:
        x[op].append(geometry(shape,c,op)[0])
        y[op].append(np.median([v['total_s'] for v in r['rows'] if v['operation']==op]))
    x['build'].append(estimate(np.zeros(shape),c)['build_features'])
    y['build'].append(r['build_s'])
t=time.perf_counter()
fits={op:nnls(x[op],y[op])[0] for op in [*OPS,'build']}
fit_s=time.perf_counter()-t
for op,b in fits.items():np.testing.assert_allclose(b,model['build_coefficients'] if op=='build' else model['coefficients'][op],atol=1e-12)
raw=defaultdict(list)
for r in read(S/'paired_validation.csv'):
    if r['dataset']=='IndianPine':raw[r['configuration'],r['operation']].append(float(r['total_s']))
for r in read(D/'validation_time.csv'):raw[r['id'],'pca'].append(float(r['total_s']))
memory=defaultdict(list)
for r in read(D/'validation_memory.csv'):memory[r['condition']].append(int(r['peak_lifetime_rss_bytes']))
out=[]; candidates=[]
for w,counts in cfg['workloads'].items():
    scores={}
    for cid,peaks in memory.items():
        r=json.loads((S/'records'/('IndianPine_'+cid+'.json')).read_text())
        feasible=(max(r['peak_rss_bytes'],max(peaks))<=512*2**20 and r['stored_bytes']<=1.5*a.nbytes)
        assert len(peaks)==3 and all(len(raw[cid,op])==20 for op in [*OPS,'pca'])
        cost=r['build_s']+sum(n*statistics.median(raw[cid,op]) for n,op in zip(counts,[*OPS,'pca']))
        candidates.append(dict(workload=w,id=cid,eligible=feasible,seconds=cost,build_s=r['build_s'],stored_bytes=r['stored_bytes'],peak_bytes=max(r['peak_rss_bytes'],max(peaks))))
        if feasible:scores[cid]=cost
    fixed=cfg['baseline']; best=min((cid for cid in scores if cid!=fixed),key=scores.get)
    for d in [k for k in locked['decisions'] if k['workload']==w]+[dict(choice=fixed,method='fixed',selection_s=0)]:
        cid=d['choice']; method=d['method']
        overhead=d['selection_s']+(model['calibration_full_wall_s']+fit_s if method!='fixed' else 0)+(locked['pca_calibration_s'] if method=='PCA-aware' else 0)
        out.append(dict(workload=w,method=method,choice=cid,best=best,best_s=scores[best],time_s=scores[cid],excess_pct=100*(scores[cid]/scores[best]-1),total_s=scores[cid]+overhead,net_s=scores[fixed]-scores[cid]-overhead,eligible=len(scores)-1))
ratios=[]
for layout in cfg['validation_layouts']:
    vals=[statistics.median(raw[f'c{layout}_d{depth}','pca']) for depth in [0,2,4]]
    ratios.append(max(vals)/min(vals))
save('results.json',dict(choices=out,original_fit_replay_s=fit_s,depth_max_min_ratios=ratios,candidates=candidates))
