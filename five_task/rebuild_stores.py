"""Recreate the Indian Pine stores from the Supplementary File 3 array."""
from experiment import S
import selector_experiment as selector
import zarr,numcodecs
zarr.config.set({'async.concurrency':4,'threading.max_workers':4})
numcodecs.blosc.set_nthreads(1)
for config in selector.CONFIGS:
    selector.worker(config,'IndianPine',0)
