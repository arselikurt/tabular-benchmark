# Tabular Data Learning Benchmark — CS436/536 Final Project

**Arseli Kurt and Furkan Helvaci**

Binghamton University — CS436/536 Machine Learning, Fall 2026

## About the Project

For our final project, we worked on [Why do tree-based models still outperform deep learning on typical tabular data?](https://proceedings.neurips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf) by Grinsztajn, Oyallon, and Varoquaux (NeurIPS 2022).

We reproduced selected Random Forest and MLP results, then investigated one finding from the paper: neural networks can be more sensitive to irrelevant input features than tree-based models. Our goal was to improve the original MLP's accuracy when irrelevant columns were added.

This project builds on the authors' [tabular-benchmark repository](https://github.com/LeoGrin/tabular-benchmark), revision `9d54cf5`. Their original documentation is preserved in [README_UPSTREAM.md](README_UPSTREAM.md).

## What We Changed

We kept the original benchmark as our base and added:

- A [local CPU runner](course_project/run.py) that reuses the upstream data splits, training, and evaluation.
- [Trainable input gates](course_project/feature_gates.py) that learn to weight features before the first MLP layer.
- [Permutation-based input screening](course_project/screening.py) that selects columns using training data before fitting the MLP.
- Matched comparisons of the original MLP, modified MLPs, and Random Forest under the same data and noise conditions.
- Correlated-noise pilots and scripts for saving and summarizing experimental results.

## Experiments and Results

Our main experiments used **MagicTelescope, pol, and house_16H**. The reproduced clean Random Forest and MLP means differed from the authors' released defaults by less than 0.34 percentage points.

The original MLP was more sensitive to added irrelevant columns than Random Forest. Our learned gates did not improve its average robustness, so we tested permutation-based screening as an alternative.

The table shows mean test accuracy across the three datasets and seeds 3–5. Each model comparison uses the same machine, environment, data splits, and independent noise draws.

| Added irrelevant columns | Original MLP | Screened MLP | Random Forest |
| --- | ---: | ---: | ---: |
| 0% | 88.62% | 89.06% | 90.66% |
| 50% | 87.20% | 88.76% | 90.21% |
| 100% | 85.42% | 88.80% | 89.98% |

At 100% added columns, screening improved mean MLP accuracy by **3.39 percentage points** and closed approximately **74%** of the gap to Random Forest. The forest still had the highest mean accuracy. See the [matched results](course_project/results/screening_forest/paired_accuracy.csv) for the comparisons.

We also ran supplementary correlated-noise pilots on [MagicTelescope](course_project/MAGIC_CORRELATED_PILOT.md) and [Bank Marketing](course_project/CORRELATED_NOISE_PILOT.md). Gains varied across datasets. The code and results for these pilots and the unsuccessful gate experiment remain in the repository.

## Team Contributions

### Arseli Kurt — [@arselikurt](https://github.com/arselikurt)

- Reproduced and analyzed the original Random Forest and MLP results.
- Implemented the local runner, trainable gates, and permutation-based screening.
- Ran the noise experiments, matched forest comparisons, and correlated-noise pilots.
- Analyzed the findings and integrated the report and presentation.

### Furkan Helvaci — [@furkanhelvaci](https://github.com/furkanhelvaci)

- Independently reran the original and screened MLP on pol using a separate Mac.
- Compared his results with the main experiments and checked data and test split consistency.
- Documented the findings and contributed his verification through [PR #2](https://github.com/arselikurt/tabular-benchmark/pull/2).

## Running the Experiments

We used Python 3.9.6, PyTorch, and scikit-learn on Apple silicon. Follow the [course project README](course_project/README.md) for installation, dataset preparation, and commands to reproduce the experiments. It also links to the screening protocol and independent verification notes.

## Project Files

- [Course project code and documentation](course_project/)
- [Experimental results](course_project/results/)
- [Final report (PDF)](course_project/deliverables/Final_Project_Report.pdf)
- [Presentation (PowerPoint)](course_project/deliverables/Final_Project_Presentation.pptx)
- [Report source (LaTeX)](course_project/report/main.tex)
- [Original benchmark documentation](README_UPSTREAM.md)

## References

Grinsztajn, L., Oyallon, E., and Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on typical tabular data?* Advances in Neural Information Processing Systems, 35, 507–520.

[Original paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf), [original repository](https://github.com/LeoGrin/tabular-benchmark), and [datasets on Hugging Face](https://huggingface.co/datasets/inria-soda/tabular-benchmark).

Credit for the original benchmark implementation goes to its authors. This repository contains our course project extensions.
