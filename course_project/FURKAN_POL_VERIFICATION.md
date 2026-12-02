# Independent H3 verification on pol

Furkan Helvaci, December 1, 2026

I reran the original MLP and screened MLP on `pol` using the committed method and the handoff supplied by Arseli. The 12 fresh fits produced a mean screening gain of **7.082153 percentage points at 100% added noise** and **1.322002 points on clean data**. All three full-noise pairs improved. The screen removed all 78 injected columns across those three fits.

The declared [H3 protocol](SCREENING_PROTOCOL.md) averages results across three datasets. This run independently checks its `pol` component. Independent `house_16H` verification remains pending.

## Source and environment

- Source commit: `c8c9148cbf378ac5dcea9b4c78628e43beab2df7`, downloaded from the team fork's `main` branch.
- Verification branch: `furkan/verify-h3-pol`.
- Machine: Apple M3, 16 GiB RAM, native `arm64`, macOS 27.0.1.
- Interpreter: `/usr/bin/python3`, Python 3.9.6 built with Clang 17.0.0. The fresh project `.venv` uses pip 21.2.4 and setuptools 58.0.4.
- All 95 pins in `requirements-macos-arm64.txt` match the installed packages. `pip check` reports no broken requirements.
- Key versions: NumPy 1.23.5, pandas 1.5.3, SciPy 1.9.3, scikit-learn 1.1.2, PyTorch 1.10.1, skorch 0.10.0, OpenML 0.12.2, and XGBoost 1.7.6.
- Execution: CPU, one Torch thread. Both models ran sequentially in the same environment with the same dataset splits and noise draws.

The original study used an Apple M5 with 24 GB RAM, macOS 26.5.1, and a different build of Python 3.9.6. The exact hardware, OS, Python build and SSL library therefore differ. The [environment record](results/verification/furkan-pol-environment.json) includes the full package inventory, experiment settings, source and output hashes, and data provenance.

## Setup and execution

I created a fresh environment with `/usr/bin/python3 -m venv .venv`, installed the pinned pip/setuptools versions, and installed the committed package lockfile. The first install stopped during the PyYAML download after a timeout and DNS errors. Retrying the same lockfile with `--timeout 60 --retries 3` succeeded without changing package versions.

I copied `prepare_verification_data.py` and `verify_h3_subset.py` unchanged from Arseli's supplied handoff. The handoff reports that the runner's original download endpoint returns an HTML error document. I used the supplied data helper to populate the existing cache from `https://openml.org/datasets/0004/44122/dataset_44122.arff`. The downloaded file has 1,151,365 bytes and MD5 `f4c79b9d56e5eaea043a35cab068d2f5`, matching the original data. The runner verified the cached checksum again.

The data command used `SSL_CERT_FILE="$(.venv/bin/python -m certifi)"`. System certificates were unchanged. The local Apple Python build uses LibreSSL 2.8.3, so urllib3 emitted `NotOpenSSLWarning` during imports. Dataset preparation and all training runs completed successfully. Writable Matplotlib and XDG cache locations are set below to avoid cache permission warnings.

From the repository root, I ran:

```sh
set -o pipefail
MPLCONFIGDIR="$PWD/.venv/matplotlib-cache" \
XDG_CACHE_HOME="$PWD/.venv/cache" \
.venv/bin/python -u course_project/run.py \
  --datasets pol --models mlp screened_mlp --seeds 3 4 5 \
  --noise 0 100 --noise-kind independent --epochs 300 \
  --output course_project/results/verification/furkan-pol.csv \
  2>&1 | tee course_project/results/verification/furkan-pol-run.log

.venv/bin/python course_project/verify_h3_subset.py \
  --dataset pol \
  --runs course_project/results/verification/furkan-pol.csv \
  --reference course_project/results/screening/runs.csv \
  --output course_project/results/verification/furkan-pol-check
```

The raw [CSV](results/verification/furkan-pol.csv) and [run log](results/verification/furkan-pol-run.log) come from this 300-epoch-cap run. Validation-based early stopping ended individual fits at 53 to 132 epochs. I preserved the experiment code, architecture, optimizer, preprocessing, screening parameters, seeds and noise settings. I did not tune the method against these test results.

## Pairing and completeness checks

The validator accepted exactly 12 unique conditions: three seeds, two noise levels and two models. Every fit used 7,057 outer training rows, 907 outer validation rows and 2,118 test rows. The four rows for each seed share the following test fingerprint, and every fingerprint matches the committed reference.

| Seed | Test hash |
| --- | --- |
| 3 | `cba4dafecd50bfa9` |
| 4 | `4643c565cc6db699` |
| 5 | `3eef883af4bc0996` |

The checks also passed for finite accuracies, epoch limits, task identity, split sizes and feature counts. All 12 retained-feature counts match the reference. Matching hashes establish identical original test features and labels. They do not imply identical optimization behavior across machines.

## Mean test accuracy

All differences below use unrounded scores and are measured in percentage points.

| Added noise | Model | Original-study reference | My rerun | Rerun minus reference, pp |
| --- | --- | ---: | ---: | ---: |
| 0% | mlp | 92.650299% | 92.839156% | +0.188857 |
| 0% | screened_mlp | 93.972301% | 94.161158% | +0.188857 |
| 100% | mlp | 86.480957% | 86.166195% | -0.314762 |
| 100% | screened_mlp | 93.248347% | 93.248347% | +0.000000 |

The clean screening gain is **+1.322002 pp**, matching the reference gain. At full noise the gain is **+7.082153 pp**, compared with the reference **+6.767391 pp**, a difference of **+0.314762 pp**. Both numerical criteria from H3 hold for this dataset: at least +1 pp at full noise and a clean-data change of at least -1 pp. This supports the `pol` component of the original H3 result.

## All 12 runs against the reference

| Seed | Added noise | Model | My test accuracy | Reference accuracy | Difference, pp | Epochs, mine / reference |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 3 | 0% | mlp | 93.106704% | 93.767705% | -0.661001 | 77 / 106 |
| 3 | 0% | screened_mlp | 93.862134% | 94.664778% | -0.802644 | 92 / 100 |
| 3 | 100% | mlp | 87.771483% | 88.290840% | -0.519358 | 59 / 67 |
| 3 | 100% | screened_mlp | 94.050992% | 94.192635% | -0.141643 | 94 / 102 |
| 4 | 0% | mlp | 92.398489% | 92.162417% | +0.236072 | 86 / 73 |
| 4 | 0% | screened_mlp | 93.720491% | 93.201133% | +0.519358 | 81 / 82 |
| 4 | 100% | mlp | 83.758263% | 85.410765% | -1.652502 | 53 / 60 |
| 4 | 100% | screened_mlp | 93.012276% | 92.067989% | +0.944287 | 92 / 81 |
| 5 | 0% | mlp | 93.012276% | 92.020774% | +0.991501 | 100 / 81 |
| 5 | 0% | screened_mlp | 94.900850% | 94.050992% | +0.849858 | 132 / 85 |
| 5 | 100% | mlp | 86.968839% | 85.741265% | +1.227573 | 55 / 55 |
| 5 | 100% | screened_mlp | 92.681775% | 93.484419% | -0.802644 | 88 / 79 |

All 12 individual test accuracies differ from their corresponding reference rows. The largest absolute difference is **1.652502 pp**, for the original MLP on seed 4 at full noise. Most fits also stopped at different epochs. The full-noise screened mean happens to match the reference mean even though its individual scores differ. The paired accuracy differences for full-noise seeds 3, 4 and 5 are **+6.279509**, **+9.254013** and **+5.712937 pp**, respectively.

The hardware, OS and interpreter-build differences may affect numerical optimization and checkpoint selection. This run does not isolate which difference caused the score changes. The data checksum, test fingerprints, package pins and retained-column counts matched, and every recorded comparison is retained rather than adjusted to the published values. The generated [comparison table](results/verification/furkan-pol-check/comparison.csv) and [summary](results/verification/furkan-pol-check/summary.json) contain the unrounded differences.

## Screening and retained columns

`run.py` passes only outer training features and labels to `select_inputs`. The selector uses the 80% optimization portion selected by `CVSplit(5, stratified=True)`. It bins each column into at most 16 quantile bins and measures mutual information with the binary label. Each of 64 shuffled-label trials contributes its maximum feature score to the null distribution. The plus-one permutation p-value must be at most 0.05 to retain a column. If no column passes, the existing method retains all columns. The learned mask is then applied to validation and test features.

| Seed | Added noise | Original columns retained | Injected columns retained |
| --- | --- | ---: | ---: |
| 3 | 0% | 17 / 26 | 0 / 0 |
| 3 | 100% | 17 / 26 | 0 / 26 |
| 4 | 0% | 17 / 26 | 0 / 0 |
| 4 | 100% | 16 / 26 | 0 / 26 |
| 5 | 0% | 17 / 26 | 0 / 0 |
| 5 | 100% | 16 / 26 | 0 / 26 |

At full noise, each run starts with 26 original and 26 added columns. Screening retained 17 original columns on seed 3 and 16 on seeds 4 and 5, with zero added columns retained in every case. It removed **78 of 78 injected columns** across the three runs. Those counts reproduce the reference exactly.

This is a single-column association screen. It can discard an input that is useful only through interactions with other inputs. The evidence covers this numerical binary-classification dataset with synthetic independent noise. It does not independently re-estimate the three-dataset H3 aggregate or establish a runtime improvement.
