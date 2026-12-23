"""Replay the comparisons using released records; no source image required."""
from pathlib import Path
import hashlib,json,statistics
D=Path(__file__).resolve().parent
def read(f):return json.loads((D/f).read_text())
cfg=read('protocol.json')
profiles=read('workloads.json')
pred=read('predictions.json')
ops=['overview','region','plane','scroll','spectra','sam','pca']
ids=[i for i,_,_ in cfg['candidates']]
data=[read(f.name) for f in D.glob('obs_*.json')]
assert len(data)==len(ids)*len(ops)*cfg['blocks']
rows={}
for i in ids:
    build=read('build_'+i+'.json')
    subset=[r for r in data if r['id']==i]
    medians={}
    for op in ops:
        values=[r for r in subset if r['op']==op]
        assert sorted(int(r['block']) for r in values)==list(range(1,cfg['blocks']+1))
        medians[op]=statistics.median(r['total_s'] for r in values)
    peak=max([r['peak_bytes'] for r in subset]+[build['peak_bytes']])
    rows[i]=dict(build_s=build['build_s'],stored_bytes=build['bytes'],peak_bytes=peak,median_s=medians,
                 measured_eligible=peak<=24*2**30 and build['bytes']<=1.5*510*638*1514*8,
                 objective_s={w:build['build_s']+sum(medians[op]*n for op,n in zip(ops,counts)) for w,counts in profiles.items()})
# Match complete task outputs across all stores and blocks, including component images.
outputs={}
for op in ops:
    hashes={tuple(r['output_hashes']) for r in data if r['op']==op}
    assert len(hashes)==1,(op,len(hashes))
    outputs[op]=list(hashes.pop())
comparisons={}
for w in profiles:
    winner=min((i for i in ids if rows[i]['measured_eligible']),key=lambda i:rows[i]['objective_s'][w])
    choice=pred['choices']['40'][w]
    times={i:r['objective_s'][w] for i,r in rows.items()}
    comparisons[w]=dict(fastest=winner,conditional_choice=choice,excess_pct=100*(times[choice]/times[winner]-1),
                         saved_vs_fixed_s=times['fixed']-times[choice],saved_after_selection_s=times['fixed']-times[choice]-pred['selection_s'])
# Descriptive sensitivity using the observed time in each block instead of task medians.
for w,counts in profiles.items():
    block_totals=[]
    for block in range(1,cfg['blocks']+1):
        times={}
        for i in ids:
            measurements={r['op']:r['total_s'] for r in data if r['id']==i and int(r['block'])==block}
            times[i]=rows[i]['build_s']+sum(n*measurements[op] for n,op in zip(counts,ops))
        eligible=[i for i in ids if rows[i]['measured_eligible']]
        block_totals.append(dict(times=times,fastest=min(eligible,key=times.get)))
    comparisons[w]['single_block_totals']=block_totals
(D/'results.json').write_text(json.dumps(dict(rows=rows,comparisons=comparisons,verified_hashes=outputs),indent=2))
