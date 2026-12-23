# hOME-Zarr

Core research software for *hOME-Zarr: A Workload-Aware Framework for Hyperspectral Imaging Storage and Analysis* by Rui Tang and Mikhail Y. Berezin. This code snapshot corresponds to the final MB16_RTF manuscript. The calibrated models and experiment protocols are included. Study measurements and image arrays are distributed separately through the study evidence packages and data deposit.

## Quick start

Use Python 3.12 on macOS or Linux. From the repository root, install the research dependencies and run the original six-operation selector on a local copy of the Indian Pine TIFF.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p work
python current_study/reproduce_example.py --source-tiff /path/to/19920612_AVIRIS_IndianPine_Site3.tif --output work/indian-pine-recommendation.json
```

The example verifies the TIFF checksum and uses the first 64 spectral channels. With 10,000 operations, a storage budget of 1.5 times logical input size, and a memory budget of 512 MiB, the expected recommendation is `c5_d4`, with 32 × 64 × 64 chunks and five stored resolutions. The `--download` flag can fetch the same TIFF from Purdue. For a prepared array in channel × Y × X order and float64 format, see `python current_study/recommend.py --help`. [Indian Pine source record](https://doi.org/10.4231/R7RX991C)

## Manuscript analyses

| Manuscript section or exhibit | Entry points and dependencies |
|---|---|
| Sections 2.6–2.7 and 3.6–3.7 | `current_study/` provides the 64-band candidate grid, calibration, paired validation, and selector used in the study. |
| Section 3.4.4 and Tables 3–4 | `pca/source_preparation/prepare_indian_pine.py` prepares both spectral selections. Use `pca/mac_code/benchmark_pca.py` for new runs and `summarize_pca.py` for the archived Mac results. `validate_reference.py` checks numerical agreement. SAM in Table 4 uses the paired validation records in `current_study/`. |
| Section 3.8 and Table S3 | `five_task/experiment.py` implements the PCA-aware selector evaluation. `five_task/evaluate.py` replays the comparisons using timing records. |
| Section 3.9 and Table S4 | `beef_transfer/transfer.py` evaluates the four frozen-model candidates on the processed 510-band cube on macOS. `beef_transfer/summarize.py` replays the comparison using only the observation records. |
| Section 3.11, Figure 9 and Appendix A | `converter_mac/` contains the available Apple Silicon Mac converter source and its build script. See the [converter README](converter_mac/README.md). |

The original 64-band comparison uses fixed configuration `c4_d4`, with 32 × 64 × 32 chunks and five stored resolutions. The PCA-aware and full Beef evaluations use the same chunk dimensions with three stored resolutions for their fixed comparator.

## Replay recorded results

Use a separate working copy because the analysis scripts write their results into their study directories. Unpack the matching study evidence archives alongside that copy.

- `OME-Zarr_Selector_Evidence_2026-11-30.zip`
- `PCA_Mac_Replication_Evidence_2026-11-30.zip`
- `Five_task_optimizer_evidence.zip`
- `Beef_510_band_transfer_evidence.zip`

- **Original selector.** Copy the `calibration_replay/` directory and `paired_validation.csv` from the selector evidence archive's `current_study/` into the working copy's `current_study/`. Run `python current_study/verify_release.py` to check the calibration fit, the 16,200 paired records, and the 72 selected scenarios.
- **Mac PCA.** Run `python pca/mac_code/summarize_pca.py --results-root /path/to/mac_results --output work/pca-report`. Use the directory in the Mac PCA evidence archive containing the `IndianPine64` and `IndianPine220` result directories. For the archived independent numerical check, pass `--independent-validation /path/to/independent_reference_validation.json`. New measurements require canonical float64 arrays. The source-preparation entry point accepts the same TIFF as the quick start.
- **Five-task Indian Pine.** With the original selector records in place, copy the `calibration_*.csv` and `validation_*.csv` files from the five-task evidence archive's `ome_five_task_2026-12-15/` into `five_task/`. Copy the included `IndianPine.npy`, or an identical array created by the source-preparation program, to `current_study/inputs/IndianPine.npy`. Run `python five_task/evaluate.py`. A fresh coefficient-fit replay may slightly change reported overhead time.
- **Beef transfer.** Copy `build_*.json`, `obs_*.json`, and `predictions.json` from the Beef transfer evidence archive's `ome_beef_transfer_2026-12-15/` into `beef_transfer/`. Run `python beef_transfer/summarize.py`. To gather new timing observations, set `BEEF_ARRAY` to the verified float64 full cube and run `python beef_transfer/transfer.py` on macOS using a fresh working copy. The expected input SHA-256 is `4c4ef17f0531bc2e47d0bbade0c2ad0e4f60b1d8e1b440122a4d8d33a2c7ba87`.

The manuscript names the [study repository](https://github.com/rtang2014/Hyperspectral_Benchmark) and [data deposit](https://doi.org/10.17632/z9w6jfw2fv). The original measured records, figures and reports are distributed as supplementary evidence. `CHECKSUMS.sha256` records the files in this code snapshot.
