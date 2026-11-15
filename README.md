# Neural Signatures of Alzheimer's Disease Genetic Risk

> Predicting APOE ε4 and PICALM carrier status from resting-state EEG and fMRI in cognitively healthy middle-aged adults, to explore pre-symptomatic neural mechanisms underlying Alzheimer's disease risk.
---

## Project Status

**In progress** — current focus: resting-state EEG preprocessing, feature extraction, and first-pass classification.

**Primary analysis** — follow these notebooks in order:

| Notebook | Purpose |
|---|---|
| [01 — Cohort overview](notebooks/primary_analysis/01_Cohort_Overview.ipynb) | Metadata, genotype groups and example recordings |
| [02 — EEG preprocessing](notebooks/primary_analysis/02_EEG_Preprocessing.ipynb) | Batch cleaning and QC |
| [03 — EEG features](notebooks/primary_analysis/03_EEG_Features.ipynb) | Cohort feature preparation |
| [04 — Primary analysis](notebooks/primary_analysis/04_Primary_Analysis.ipynb) | Nested CV, performance and final selected model |

**Additional exploration** — optional walkthroughs:

- [Exploring EEG preprocessing](notebooks/exploratory/Exploring_EEG_Preprocessing.ipynb)
- [Exploring EEG feature extraction](notebooks/exploratory/Exploring_EEG_Features.ipynb)

The exploratory notebooks explain development choices and are not required to
run the primary analysis. Both use the same repository data directories.

---

## Scientific Background

Alzheimer's disease (AD) is the leading cause of dementia, affecting more than 50 million people worldwide. While no single gene is diagnostic of AD, genetic predisposition plays a significant role in disease onset and progression. The APOE ε4 allele is the strongest known genetic risk factor for late-onset AD, heterozygous carriers face an approximately 3-fold increased risk, while homozygous carriers face up to 14-fold increased risk. PICALM variants represent a secondary, mechanistically distinct risk factor.

Despite their well-established association with AD risk, the mechanisms by which these genes confer susceptibility remain incompletely understood. Critically, their biological effects are thought to manifest decades before any clinical symptoms emerge, suggesting a window in which pre-symptomatic neural changes may be detectable.

This project investigates whether such changes are measurable through non-invasive brain recordings in cognitively healthy adults. Specifically, it asks:
1. **Can resting-state EEG and fMRI features predict APOE ε4 carrier status** in cognitively healthy middle-aged adults?
2. **Which neural features drive that prediction** and are they consistent with known Alzheimer's biomarkers?
3. **Do the same signatures appear in PICALM risk carriers**, or do these genetically distinct risk pathways produce distinct neural phenotypes?
4. **Are the findings consistent with current understanding of AD pathology** and do they support the hypothesis that genetic risk manifests as measurable neural phenotypes decades before clinical onset?

The approach is motivated by prior work (Dzianok & Kublik, 2025) showing AD-like EEG/fMRI features in asymptomatic APOE/PICALM carriers. This project extends that work by applying machine learning classification with SHAP-based interpretability, enabling feature-level interrogation rather than group-level comparison alone.

---

## Dataset

**PEARL-Neuro Database**
*Polish Electroencephalography, Alzheimer's Risk-genes, Lifestyle and Neuroimaging*

| Property | Detail |
|---|---|
| Source | OpenNeuro `ds004796` |
| DOI | [10.18112/openneuro.ds004796.v1.0.4](https://doi.org/10.18112/openneuro.ds004796.v1.0.4) |
| N (neuroimaging subset) | ~79 participants |
| Age range | 50–63 years |
| EEG channels | 128 electrodes |
| Modalities | EEG, fMRI, genetics, psychometrics, blood tests |
| Format | BIDS |
| Access | Open access |

Participants are cognitively healthy adults stratified by APOE and PICALM genotype. The dataset includes resting-state recordings (eyes open and eyes closed) and two cognitive tasks: the Multi-Source Interference Task (MSIT) and Sternberg's memory task.

> **Note:** Raw data is not included in this repository. Download instructions are provided below.

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/neurogenetics-ml.git
cd neurogenetics-ml
```

### 2. Set up the environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name neurogenetics-ml --display-name "Python (neurogenetics-ml)"
```

In VS Code, open the notebook and select the `Python (neurogenetics-ml)` kernel, or choose the interpreter at `.venv/bin/python`.

### 3. Download the data

Data is hosted on OpenNeuro and downloaded separately. Using AWS CLI (no account required):

```bash
# Start with one subject to explore the structure
aws s3 sync --no-sign-request s3://openneuro.org/ds004796/sub-01 data/raw/sub-01/

# Download all EEG data when ready
aws s3 sync --no-sign-request s3://openneuro.org/ds004796 data/raw/ \
  --exclude "*" \
  --include "*/eeg/*" \
  --include "participants.tsv" \
  --include "dataset_description.json"
```

### 4. Run the notebooks

Follow `notebooks/primary_analysis/` in order (01–04). If cleaned epochs and
features are already available, start with 04 to run the model evaluation.
Optional walkthroughs are in `notebooks/exploratory/`.

```bash
jupyter notebook notebooks/
```

---

## Key Dependencies

| Package | Purpose |
|---|---|
| `mne` | EEG loading, preprocessing, visualisation |
| `nilearn` | fMRI processing and connectivity |
| `scikit-learn` | Classification models, cross-validation |
| `shap` | Model interpretability |
| `numpy` / `scipy` | Numerical computing, signal processing |
| `matplotlib` / `seaborn` | Visualisation |

Full dependency list in `requirements.txt`.

---

## Results

Latest completed run: 78 participants, microstates excluded.

| Outer-CV performance | Result |
|---|---:|
| Balanced accuracy (primary metric) | 49.7% |
| Accuracy | 51.3% |
| ROC-AUC (pooled scores) | 0.503 |

**Final selected model:** XGBoost using eyes-open EEG, refitted on all 78
participants with 140 input features. The performance above evaluates the
selection procedure; the full-cohort fitted model has no independent test score.
The current internal results are approximately chance-level.

See **Results summary: performance and final selected model** at the end of
`notebooks/primary_analysis/04_Primary_Analysis.ipynb`. The fitted model is saved locally at
`reports/modelling/nested_cv_without_microstates/full_cohort_model.joblib`.

### Model evaluation

The primary analysis uses subject-level nested CV (5 outer / 3 inner folds) to select
among logistic regression, Random Forest and XGBoost with eyes-open, eyes-closed
or combined features. Selection uses inner-CV balanced accuracy; performance is
measured from outer-held-out predictions. All 78 analysed participants enter this
internal evaluation; the old train/test labels are not used as a fresh holdout.
Prior exploration means these results still require independent confirmation.

The notebook saves the protocol, fold assignments, candidate scores, selections
and predictions under `reports/modelling/nested_cv_without_microstates/`. It then
selects a candidate by CV on the full cohort and saves a fitted model for future
use. That full-cohort fit does not supply another independent performance score.
Use a fresh kernel and a new output directory when deliberately changing the
protocol; incompatible existing protocol files are rejected.

### Microstate validation status

The primary analysis excludes microstate features from primary comparisons because their
templates were learned before cross-validation. Including microstates in primary
comparisons requires learning templates separately within each training
fold, without validation or test participants.

Run the synthetic regression checks from the repository root:

```bash
python -m unittest discover -s tests -v
```

---

## References

Dzianok, P., Wojciechowski, J., Wolak, T., & Kublik, E. (2025). Alzheimer's disease-like features in resting state EEG/fMRI of cognitively intact and healthy middle-aged APOE/PICALM risk carriers. *Journal of Alzheimer's Disease*, 104(2), 509–524. https://doi.org/10.1177/13872877251317489

Dzianok, P. & Kublik, E. (2024). PEARL-Neuro Database: EEG, fMRI, health and lifestyle data of middle-aged people at risk of dementia. *Scientific Data*, 11, 276. https://doi.org/10.1038/s41597-024-03106-5

---

## Acknowledgements

Data from the PEARL-Neuro Database (OpenNeuro ds004796), collected at the Laboratory of Emotions Neurobiology, Nencki Institute of Experimental Biology PAS, Warsaw, Poland. Funded by the Polish National Science Centre (NCN).

---

## License

Code in this repository is released under the MIT License. Data belongs to the original dataset authors and is subject to its own terms — see the [OpenNeuro dataset page](https://openneuro.org/datasets/ds004796) for details.
