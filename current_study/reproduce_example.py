"""Reproduce the published independent-scene decision without building candidates."""
import argparse,hashlib,json,tempfile,urllib.request
from pathlib import Path
import numpy as np
import tifffile
from recommend import recommend
from selector_experiment import ROOT,PROFILES

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-tiff',type=Path);p.add_argument('--download',action='store_true');p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.exists():p.error('Output exists; choose a new path')
    protocol=json.loads((ROOT/'independent_scene_protocol.json').read_text())
    with tempfile.TemporaryDirectory() as temp:
        path=args.source_tiff
        if path is None:
            if not args.download:p.error('Supply --source-tiff or --download')
            path=Path(temp)/protocol['source_file'];urllib.request.urlretrieve(protocol['source_url'],path)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==protocol['source_sha256']
        a=tifffile.imread(path)[:64].astype(np.float64)
        assert hashlib.sha256(a.tobytes()).hexdigest()==protocol['benchmark_sha256']
        result=recommend(a,json.loads((ROOT/'selector_results.json').read_text()),PROFILES['mixed'],10000,int(a.nbytes*1.5),512*1024**2)
        assert result['recommended']['configuration']['id']=='c5_d4'
        args.output.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result['recommended'],indent=2))
