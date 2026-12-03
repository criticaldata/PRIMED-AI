# Task B: Valvular Hemodynamic Disease Framework

This document outlines the implementation and the planned evaluation protocol for **Task B: Valvular Hemodynamic Disease** (Aortic Stenosis, Mitral Regurgitation, Tricuspid Regurgitation) in PRIMED-AI.

---

## 1. Overview & Objectives

Task B extends the PRIMED-AI frozen-embedding probe framework to multi-target valvular disease phenotyping:

- **Aortic Stenosis (AS):** Aortic valve narrowing causing left ventricular outflow obstruction.
- **Mitral Regurgitation (MR):** Retrograde flow from the left ventricle into the left atrium during systole.
- **Tricuspid Regurgitation (TR):** Retrograde flow from the right ventricle into the right atrium, reflecting right-sided hemodynamic overload and pulmonary hypertension.

The core scientific question:
> *When expensive echocardiography is unavailable at deployment (e.g. in the Emergency Department or rural triage), how effectively can ubiquitous 12-lead ECG foundation model embeddings screen for severe valvular disease, and does the multimodal system fail loudly (near decision boundary) or silently (confidently wrong)?*

---

## 2. Pipeline Components

### 2.1 Phase 1 (P1): MedSpacy Clinical NER & ConText Label Extraction
- **Script:** `scripts/extract_valvular_labels.py`
- Extracts severity grades ($0=\text{None}$, $1=\text{Mild}$, $2=\text{Moderate}$, $3=\text{Severe}$) and clinical gates from MIMIC-IV discharge summaries.
- Includes **ConText assertion filtering** (excludes `FAMILY` history, `POSSIBLE_EXISTENCE` rule-outs) and **quantitative Doppler rules** ($\text{AVA} \le 1.0\text{ cm}^2$, $\text{Mean Gradient} \ge 40\text{ mmHg}$).
- Subject-level split isolation ($70\%$ Train, $10\%$ Val, $20\%$ Held-out Test) via `scripts/make_splits.py`.

### 2.2 Phase 2 (P2): Multimodal PyTorch Data Module & Manifest Synchronization
- **Module:** `src/primed_ai/data/valvular_dataset.py`
- **Builder:** `scripts/build_valvular_manifest.py`
- Provides `ValvularMultimodalDataset` and `collate_valvular_batch` supporting runtime missing-modality simulation (`mask_modality='echo'` or `mask_modality='ecg'`).

### 2.3 Phase 3 (P3): Neural Multimodal Probes & Cross-Attention
- **Architectures:** `src/primed_ai/probes/neural_valvular.py`
  - `CrossAttentionValvularProbe`: Bidirectional cross-attention between spatial Echo clip tokens ($T \times 1024$) and ECG tokens ($1 \times 768$).
  - `ConcatMLPValvularProbe`: Fused concatenation baseline.
  - `MultiTaskValvularHead`: Shared trunk predicting binary clinical gates and ordinal severity grades.
- **Training Script:** `scripts/train_valvular_neural_probes.py`

---

## 3. Status: no results yet

Task B has code and no reported results. Nothing here has been run on real EchoJEPA or
HuBERT-ECG embeddings.

Earlier versions of this guide carried a cohort prevalence table and a held-out AUROC
table. Both are removed:

- The AUROC and loud-vs-silent numbers came from `scripts/train_valvular_probes.py` at a
  time when it built its inputs from the labels (Gaussian noise plus a shift on fixed
  dimensions for positive rows). They measured that planted shift, not the encoders. See
  #91.
- The prevalence table came from one `--limit 10000` extraction with no saved artifact, and
  the query has no `ORDER BY`, so it can't be reproduced. Its "ICD-10 recall 100%" was true
  by construction, since an ICD code is one of the inputs to the label. See #94.

The scripts now refuse to run without real embeddings: the manifest builder fails when an
embedding parquet is missing, and the dataset and both training scripts fail on a manifest
with no embedding columns.

What has to happen before numbers go back in is tracked under the Task B milestone,
starting with the label source audit (#92), study-level labels (#94) and the paired
manifest with a prevalence gate (#95).

---

## 4. Known limits of the current code

- Labels are admission-level, from discharge summaries, with `grade >= 2 OR ICD code`
  as the gate. They are not tied to an echo study (#94).
- The manifest joins embeddings on `subject_id`, not on the study (#95).
- Loud-vs-silent is computed inline with fixed 0.5 / 0.35 thresholds and does not go
  through `primed_ai.failure` (#98).
- Rows without a usable embedding in both modalities are dropped at load, with the count
  logged. They are never zero-filled.

### How the probes treat labels, masking and folds (#112)

- A study with no label for a valve is neither positive nor negative for it. It is left
  out of that target's fit, loss and metrics, and counted as `n_missing_label`.
- The linear probes simulate a missing modality by zeroing its columns after the scaler,
  which is the training mean. Zeroing the raw embedding reaches the model as `-mean / std`.
- The neural probes simulate it differently: the probe replaces the modality with zeros
  (`mask_echo` / `mask_ecg`), as Task A does. Both scripts write which one they used to
  `metrics.json` as `missing_modality_masking`. Whether zeros are the right simulation is #103.
- In the neural loss the ordinal grade term, like the gate term, skips a study that has no
  label for that valve.
- Inner CV for the linear probes is `StratifiedGroupKFold` on `subject_id`. With few
  positive patients it uses fewer folds and logs it; with fewer than two it stops.
- Bootstrap AUROC intervals report `n_auroc_replicates` and `n_auroc_discarded`.
- Test intervals resample patients, not studies (`resample_indices(groups=subject_id)`,
  as Task A's E07 does since #118): a drawn patient brings all of its studies. Each target
  records `resampling_unit` and `n_patients`; `metrics.json` records `n_test_patients`.
  A manifest without `subject_id`, or a row with a missing one, is an error.
- Clip-level echo embeddings `(N_clips, 1024)` are padded per batch with an `echo_mask`
  for the neural probes, and mean-pooled per study for the linear probes.
- The neural script selects its checkpoint on the mean validation AUROC over the targets
  that have both classes in validation, and bootstraps on the test split only.

---

## 5. Quickstart & Reproducibility

### Install the NER dependencies:
```bash
pip install -e ".[valvular]"
```

### Run Clinical NER Extraction:
```bash
export GCP_PROJECT_ID=<your-billing-gcp-project>
python scripts/extract_valvular_labels.py
```

### Generate Subject-Level Splits:
```bash
python scripts/make_splits.py \
  --input cohort/valvular_cohort.parquet \
  --output cohort/valvular_cohort_with_splits.parquet \
  --subject-splits cohort/valvular_subject_splits.csv \
  --manifest logs/valvular_splits.json
```

### Build the manifest (needs both embedding parquets):
```bash
python scripts/build_valvular_manifest.py
```

### Train Cross-Attention Neural Probes & Evaluate MFA:
```bash
python scripts/train_valvular_neural_probes.py --model cross_attn --epochs 25
```

### Run Unit Tests:
```bash
pytest tests/test_valvular_probes.py tests/test_valvular_dataset.py \
  tests/test_neural_valvular_probes.py tests/test_valvular_m14_fixes.py
```
