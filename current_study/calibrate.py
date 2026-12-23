"""Account for the complete calibration build and measurement lifecycle."""
import json,subprocess,sys,time
from pathlib import Path
from selector_experiment import ROOT,TRAIN,CONFIGS,dump
if len(sys.argv)>1:
    import selector_experiment as experiment
    experiment.ROOT=ROOT/'calibration_replay'
    config=next(c for c in CONFIGS if c['id']==sys.argv[2])
    dump(experiment.ROOT/'records'/f'{sys.argv[1]}_{sys.argv[2]}.json',experiment.worker(config,sys.argv[1],20))
else:
    folder=ROOT/'calibration_replay';folder.mkdir();(folder/'records').mkdir();(folder/'inputs').symlink_to(ROOT/'inputs',target_is_directory=True)
    start=time.perf_counter()
    for name in ('Beef','Canola'):
        for config in sorted(TRAIN):
            subprocess.run([sys.executable,__file__,name,config],check=True)
            print('Calibration',name,config,flush=True)
    dump(folder/'cost.json',{'full_calibration_wall_s':time.perf_counter()-start,'includes':'12 fresh process startups, candidate construction, full value validation, warm reads, timed reads, SAM checks and serialization','configurations':12,'excluded':'Original acquisition preprocessing; source-subcube extraction accounted separately'})
