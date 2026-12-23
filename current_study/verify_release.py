"""Verify released records, splits, model fitting and checksums without pixels."""
import csv,hashlib,json
from pathlib import Path
from collections import defaultdict
from selector_experiment import ROOT,OPS,TRAIN,CONFIGS,geometry
import numpy as np
from scipy.optimize import nnls

def main():
    rows=list(csv.DictReader((ROOT/'paired_validation.csv').open()));groups=defaultdict(set);hashes=defaultdict(set)
    for row in rows:
        key=(row['dataset'],row['configuration'],row['operation']);b=int(row['block']);assert b not in groups[key];groups[key].add(b);hashes[row['dataset'],row['operation']].add(row['output_sha256'])
    assert len(rows)==16200 and len(groups)==810 and all(v==set(range(20)) for v in groups.values())
    assert len(hashes)==30 and all(len(v)==1 for v in hashes.values())
    records=[json.loads(p.read_text()) for p in sorted((ROOT/'calibration_replay/records').glob('*.json'))];assert len(records)==12
    assert all(r['dataset'] in ('Beef','Canola') and r['configuration']['id'] in TRAIN for r in records)
    manifest=json.loads((ROOT/'subset_manifest.json').read_text());model=json.loads((ROOT/'selector_results.json').read_text())
    for op in OPS:
        x=[];y=[]
        for r in records:
            shape=next(m['shape'] for m in manifest if m['dataset']==r['dataset']);x.append(geometry(shape,r['configuration'],op)[0]);y.append(np.median([v['total_s'] for v in r['rows'] if v['operation']==op]))
        assert np.allclose(nnls(np.asarray(x),np.asarray(y))[0],model['coefficients'][op],rtol=1e-9,atol=1e-12)
    decisions=model['decisions'];selected=[d for d in decisions if d['status']=='selected'];assert len(decisions)==80 and len(selected)==72
    assert all(d['recommended'] not in TRAIN for d in selected) and not any(d['resource_violation'] for d in selected)
    protocol=json.loads((ROOT/'protocol.json').read_text());assert hashlib.sha256((ROOT/'selector_experiment.py').read_bytes()).hexdigest()==protocol['source_sha256']
    checksum=ROOT.parent/'CHECKSUMS.sha256';checked=0
    for line in checksum.read_text().splitlines():
        expected,name=line.split('  ',1);assert hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()==expected,name;checked+=1
    print(json.dumps({'paired_outputs':len(rows),'paired_groups':len(groups),'identical_selection_hash_groups':len(hashes),'calibration_only_refit_matches':True,'calibration_pairs':len(records),'recommendations':len(selected),'source_protocol_hash_matches':True,'checksummed_files':checked,'checks_passed':True},indent=2))
if __name__=='__main__':main()
