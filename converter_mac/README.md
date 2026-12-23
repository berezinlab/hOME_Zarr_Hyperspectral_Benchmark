# hOME-Zarr Converter for macOS

This is the Apple Silicon Mac implementation of the hOME-Zarr Converter. It reads NumPy, MATLAB, HDF5, TIFF and ENVI images, ranks storage configurations and writes an OME-Zarr store. It can verify each stored chunk against the input samples. It uses the same frozen six-operation model as the research selector in `../current_study/`.

## Run from source

Use Python 3.12. From the repository root, install the converter dependencies in a virtual environment and launch the app.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r converter_mac/requirements.txt
python converter_mac/run_converter.py
```

On an Apple Silicon Mac, `./converter_mac/build_macos.sh` builds a local app in `converter_mac/dist/`. The build uses ad hoc signing.

1. Choose an image, select its variable and axis order if required, and click **Inspect Input**. Automatic axis order uses C–Y–X for NumPy and HDF5 and Y–X–C for MATLAB logical arrays.
2. Choose a workload, number of operations, and storage and memory budgets. Click **Find Recommended Configuration**. Predictions outside the tested geometry or precision are exploratory. A manual layout is also available.
3. Choose a new `.ome.zarr` output directory and click **Convert to OME-Zarr**. Keep chunk verification selected to check every stored value against the corresponding source sample.

**Save Recommendation JSON** exports the model estimates and workload settings. Conversion writes a separate JSON with measured write time, size, memory and verification results. For MATLAB or NumPy images, wavelength values and units can be supplied in an optional spectral metadata JSON. ENVI headers can supply this metadata directly.

To test the GUI end to end with the study's 64-band Indian Pine NumPy input, run the following from the repository root. Use a new output directory.

```sh
python converter_mac/run_converter.py --smoke-test /path/to/IndianPine64.npy work/IndianPine.ome.zarr
```
