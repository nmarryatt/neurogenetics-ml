# Resting-state EEG and Alzheimer’s genetic risk

Can resting-state EEG distinguish cognitively healthy adults who carry both APOE and PICALM risk genotypes? This project analyses EEG from 78 PEARL-Neuro participants. It asks which features are associated with genotype and how accurately a model can identify genetic-group membership in a held-out participant.

**Finding.** Higher eyes-closed delta power showed a suggestive association with double-risk status, although no feature met the multiple-testing threshold. Models combining EEG features reached 55–56% balanced accuracy against a 50% majority baseline. The outcome throughout was genotype. [Primary analysis notebook](notebooks/primary_analysis/04_Primary_Analysis.ipynb)

## Results

### Which EEG features were associated with genotype?

The exploratory comparison included 21 double-risk participants (APOE ε4 carriers with PICALM rs3851179 GG) and 31 reference participants (APOE ε3/ε3 with PICALM AA or AG). The remaining 26 APOE-only participants contributed to the full-cohort analyses.

A separate logistic regression for each feature estimated the odds of double-risk membership, adjusting for age and sex. The figure highlights five eyes-closed measures motivated by earlier work in the same cohort. For each standard deviation higher log relative delta power, the estimated odds of double-risk membership were **2.15 times as high** (95% CI 1.02–4.53). The interval was wide, and the nominal *p* of 0.043 became *q* = 0.777 after false discovery rate correction across the full 327-test screen.

![Forest plot of adjusted odds ratios for five eyes-closed EEG features. The delta power estimate was above 1, and the intervals for theta, both alpha bands and fractal dimension included 1.](figures/final/eyes_closed_feature_associations_preview.png)

[Full-resolution forest plot (PNG)](figures/final/eyes_closed_feature_associations.png) · [Vector figure (PDF)](figures/final/eyes_closed_feature_associations.pdf)

### How well did EEG predict group membership?

On the same 52 participants, nested cross-validation compared logistic regression, random forest and XGBoost using 82 eligible eyes-closed features. Imputation, scaling and feature ranking were fitted within training folds. Three inner folds selected the model and, where applicable, the feature count (5, 10 or all). The table pools predictions from five held-out outer folds.

| Prediction procedure | Balanced accuracy | Accuracy | ROC-AUC |
|---|---:|---:|---:|
| Select feature count and model | 55.2% | 55.8% | 0.594 |
| Use all features and select model | 56.0% | 55.8% | 0.588 |
| Always predict the reference group | 50.0% | 59.6% | 0.500 |

The feature-selection procedure correctly classified **11 of 21 double-risk participants and 18 of 31 reference participants**. Balanced accuracy gives each group equal weight. In separate five-feature analyses of all 78 participants, balanced accuracy was 51.3% for APOE ε4 carriage and 51.4% for double-risk status versus everyone else.

**Interpretation.** Delta power is a candidate for replication. Individual prediction remained weak. The small groups and earlier exploration of this same cohort limit how confidently either result can generalise to new participants.

## Exploratory figures

The plots below follow one recording (sub-01) from the raw signal through preprocessing to an eyes-open versus eyes-closed comparison.

| Raw resting EEG | Power spectra across preprocessing stages |
|---|---|
| ![Raw resting EEG traces for sub-01](figures/exploratory/sub-01_rest_raw_eeg.png) | ![Power spectral density across preprocessing stages for sub-01](figures/exploratory/sub-01_rest_psd_preprocessing_comparison.png) |

![Posterior EEG power spectra during eyes-open and eyes-closed rest for sub-01](figures/exploratory/sub-01_rest_psd_posterior_open_vs_closed.png)

[Browse all exploratory figures](figures/exploratory/) · [Inspect the independent component plots](figures/exploratory/ica/)

## Analysis notebooks

| Notebook | What to look for |
|---|---|
| [01 · Cohort overview](notebooks/primary_analysis/01_Cohort_Overview.ipynb) | Participant metadata, genotype groups and example recordings |
| [02 · EEG preprocessing](notebooks/primary_analysis/02_EEG_Preprocessing.ipynb) | Resting-state signal cleaning and quality control |
| [03 · EEG features](notebooks/primary_analysis/03_EEG_Features.ipynb) | Feature extraction from eyes-open and eyes-closed recordings |
| [04 · Primary analysis](notebooks/primary_analysis/04_Primary_Analysis.ipynb) | Adjusted regressions, group comparisons and held-out model evaluation |

## Run locally

Clone the repository and create a Python environment from the repository root.

```bash
git clone https://github.com/nmarryatt/neurogenetics-ml.git
cd neurogenetics-ml
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name neurogenetics-ml --display-name "Python (neurogenetics-ml)"
```

Use the AWS CLI to download the public EEG files and metadata from OpenNeuro. The notebooks read recordings from `data/ds004796/` and the participant table from `data/participant_metadata/`.

```bash
aws s3 sync --no-sign-request s3://openneuro.org/ds004796 data/ds004796/ \
  --exclude "*" --include "*/eeg/*" --include "participants.tsv" \
  --include "participants.json" --include "dataset_description.json"
mkdir -p data/participant_metadata
cp data/ds004796/participants.tsv data/participant_metadata/
jupyter notebook notebooks/primary_analysis/
```

Select the `Python (neurogenetics-ml)` kernel and run notebooks 01–04 in order. With cleaned epochs and feature tables already available, start at notebook 04. Run the synthetic regression tests from the repository root with `python -m unittest discover -s tests -v`.

## Data and references

- Dzianok & Kublik (2024) describe the PEARL-Neuro dataset, collected at the Nencki Institute of Experimental Biology in Warsaw with funding from the Polish National Science Centre. [Dataset paper](https://doi.org/10.1038/s41597-024-03106-5) · [OpenNeuro dataset, version 1.0.4](https://doi.org/10.18112/openneuro.ds004796.v1.0.4)
- Dzianok et al. (2025) studied resting-state EEG and fMRI in APOE/PICALM risk carriers. Their EEG analyses motivated the five features highlighted here. [Research article](https://doi.org/10.1177/13872877251317489)

Code is released under the MIT License. The dataset has its own terms. [OpenNeuro dataset page](https://openneuro.org/datasets/ds004796)
