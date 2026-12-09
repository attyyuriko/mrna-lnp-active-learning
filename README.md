# Overcoming Domain Shift in mRNA-LNP Formulation Optimization via Active Learning, Domain-Adaptive Transfer, and Interpretable Substructure Attribution

**Author:** Yuriko Nakao (Independent Researcher, Tokyo, Japan)  
**Repository:** `attyyuriko/mrna-lnp-active-learning`

---
## Overview

This repository implements active learning and domain-shift evaluation workflows for mRNA-loaded lipid nanoparticle (mRNA-LNP) formulation datasets. In drug discovery and molecular modeling, predictive models frequently encounter out-of-distribution chemical or formulation spaces—novel structures or compositions far removed from training data—where predictive reliability is critical. Unlike small-molecule drugs, an LNP is a multi-component system assembled from several lipid constituents (such as ionizable lipids, cholesterol, helper phospholipids, and PEG-lipids) in varying molar ratios. Because delivery efficiency depends on both these multi-component combinations and experimental conditions that vary across settings, mRNA-LNP formulations serve as a rich benchmark for evaluating distribution shifts. This project investigates how molecular representations, uncertainty-aware sampling, and domain-adaptation strategies improve model generalization and sample efficiency under such shifts.

## Abstract

Machine learning (ML) has emerged as a promising tool for accelerating the discovery of ionizable lipids for mRNA lipid nanoparticles (mRNA-LNPs). However, conventional ML benchmarks rely on random train–test splits that suffer from severe chemical data leakage, masking catastrophic performance drops when models are deployed on novel chemical scaffolds or independent laboratory assays. From the public Lipid Nanoparticle Database (LNPDB; 19,528 total formulations across 42 studies), we curated a homogeneous assay-matched cohort of $N = 3,856$ HeLa mRNA-FLuc LNP formulations represented by 1,216 structural and physicochemical features, we first quantify this generalization gap: while random 5-fold cross-validation yields an inflated Spearman $\rho \approx 0.78$ (nearest-neighbor Tanimoto similarity = 0.983), structure-cluster 5-fold validation drops to $\rho = 0.341$, and leave-one-study-out (zero-shot) prediction collapses under domain shift.

To overcome static ML failure, we evaluate iterative Active Learning (AL) across two contrasting libraries representing chemical domain shift (`LM_2019`, $N = 1,080$) and assay/protocol shift (`YX_2024`, $N = 1,200$). Across 5 random seeds (20 initial formulations, 10 rounds of 20), AL reduces experimental screening requirements by **59–71%** compared to random selection, with diversity-aware Upper Confidence Bound (`UCB-Diverse`) demonstrating the highest reproducibility and largest effect sizes (Holm-adjusted paired $t$-test $p_{\text{Holm}} \le 0.0144$ for Top-1% hit discovery in both libraries; Cohen's $d_z = 9.90$ in `LM_2019` and $d_z = 2.53$ in `YX_2024`). Furthermore, Warm-Start transfer learning experiments integrating external literature data ($N \approx 2,656\text{–}2,776$) reveal a critical regime-dependent effect: naive data pooling induces **negative transfer** under assay shift (Top-1% recall drops from 43.3% to 25.0% in `YX_2024`), whereas **Target-Weighted Warm-Start** (50:50 domain weighting) boosts Top-5% discovery from 45.3% to **63.0%** while shrinking inter-seed variance by ~9-fold. Finally, leak-free out-of-fold TreeSHAP and RDKit substructure analysis identify statistically robust physicochemical design windows (all FDR $q < 0.001$) and specific privileged motifs (`MorganCnt_80`, `401`, `416`) versus structural alerts (`MorganCnt_305`), providing actionable rules for rational LNP synthesis.

---

## 1. Introduction

Ionizable lipids govern the endosomal escape, transfection efficiency, and tolerability of mRNA-LNPs. Although high-throughput combinatorial synthesis has generated public LNP datasets, integrating multi-laboratory data for predictive modeling faces two fundamental bottlenecks:
1. **Structural Leakage in Evaluation:** Random splits place close structural analogues from the same combinatorial library into both training and test sets, yielding overly optimistic accuracy that fails to generalize to unseen chemical scaffolds.
2. **Cross-Laboratory Domain Shift:** Differences in cell culture protocols, transfection reagents, luminescence assays, and lipid chemistries cause zero-shot models trained on literature data to fail in new experimental settings.

This project establishes an end-to-end, leak-free computational framework that (i) diagnoses domain shift, (ii) validates Active Learning and domain-adaptive transfer strategies for wet-lab cost reduction, and (iii) extracts chemically interpretable design rules for next-generation mRNA-LNP formulation.

---

## 2. Methods

### 2.1 Dataset Curation & Feature Engineering (`01_data_cleaning.ipynb`)
* **Dataset & Cohort Selection:** Derived from the Lipid Nanoparticle Database (LNPDB; 19,528 formulations across 42 studies), we extracted $N = 3,856$ mRNA-FLuc LNP formulations evaluated specifically in HeLa cells to eliminate cross-species, cargo-type, and cell-line confounding, applying study-wise standardized expression targets ($y$) to normalize inter-study luminescence scales. Source data were obtained from the Lipid Nanoparticle Database (Collins et al., *Nature Communications*, 2026; DOI: `10.1038/s41467-026-68818-1`).
* **Study Balancing:** Inverse square-root sample weighting ($w_i \propto 1/\sqrt{N_{\text{study}}}$, normalized to mean = 1.0000) prevents large combinatorial libraries from dominating model training.
* **Feature Matrix (`X_enh`, 1,216 dimensions, 0 NaNs):**
  * **Formulation & Dose (10):** Molar ratios (IL, helper lipid, cholesterol, PEG-lipid), IL/mRNA mass ratio, mRNA dose, and inter-lipid ratios.
  * **Physicochemical Descriptors (15):** LogP, TPSA, molecular weight (MW), molar refractivity (MR), rotatable bonds, fraction $\text{sp}^3$ carbons, H-bond donors/acceptors, and biodegradable linker flags.
  * **MACCS Keys (167):** Presence of canonical medicinal chemistry substructures.
  * **Count-based Morgan Fingerprints (1,024; radius = 2):** Substructure occurrence counts rather than binary bits, capturing quantitative chain-length and branching effects.

### 2.2 Validation, Active Learning & Statistical Testing (`02`, `03`, `05`)
* **Leak-Free Cross-Validation:** Ionizable lipids were clustered by chemical structure (`GroupKFold`, Structure Cluster 5-Fold) and evaluated alongside Leave-One-Study-Out (zero-shot) splits.
* **Active Learning (Cold-Start):** Simulated on `LM_2019` ($N = 1,080$) and `YX_2024` ($N = 1,200$) across 5 seeds (42–46), starting from 20 random formulations and selecting 20 formulations/round for 10 rounds (220 tested total) using a 10-model Huber-loss LightGBM ensemble. Four acquisition strategies were compared: `Random`, `Greedy` ($\mu$), `UCB` ($\mu + \sigma$), and `UCB-Diverse` (uncertainty-aware selection with chemical diversity enforcement).
* **Transfer Learning (Warm-Start):** External literature formulations ($N = 2,656$ for `YX_2024`; $N = 2,776$ for `LM_2019`) were integrated into the AL loop under two weighting regimes:
  * `Warm-Start (Naive)`: Target samples weighted equally to the mean external sample weight (pure data-volume pooling).
  * `Warm-Start (Weighted)`: Total weight of observed target-lab samples matched 50:50 against total external literature weight.
* **Statistical Validation:** Paired two-sided $t$-tests with Holm–Bonferroni multiple-testing correction, paired effect sizes (Cohen's $d_z$), one-sided Wilcoxon signed-rank tests, and normalized learning-curve Area Under the Curve (AUC).

### 2.3 Mechanistic Interpretation (`04_shap_interpretation.ipynb`)
* Out-of-fold (OOF) TreeSHAP values were computed strictly across Structure Cluster 5-Fold splits with early stopping (OOF Spearman $\rho = 0.369$; mean validation $\rho = 0.354$).
* Top-5% vs. Bottom-50% formulations were compared via Mann–Whitney $U$ tests with Benjamini–Hochberg FDR correction ($q$-values), and top Morgan FP bits were mapped back to representative lipid structures using RDKit (`DrawMorganBit`).

---

## 3. Results

### 3.1 Generalization Gap & Domain Shift
Random 5-fold CV achieved Spearman $\rho \approx 0.78$ solely due to extreme structural overlap (nearest-neighbor Tanimoto similarity = 0.983). Enforcing Structure Cluster 5-Fold dropped performance to $\rho = 0.341$, and zero-shot prediction on unseen studies collapsed, confirming that static literature models cannot directly guide novel wet-lab campaigns.

![Figure 1: Generalization Gap and Domain Shift](figures/fig1_generalization_gap_and_domain_shift.png)

---

### 3.2 Active Learning Efficiency & Statistical Significance
Iterative AL reduced the experimental budget needed to identify Top-5% / Top-1% formulations by **59–71%** relative to random screening.

![Figure 2: Active Learning 4-Strategy Comparison](figures/fig2_active_learning_4strats.png)

**Table 1. Statistical validation of Cold-Start Active Learning at Round 10 (220 formulations tested; 5 paired seeds vs. Random).**

| Study | Metric | Strategy | Strategy Mean | Random Mean | Cohen's $d_z$ | Paired $t$-test $p$ | $p_{\text{Holm}}$ | Wilcoxon 1-sided $p$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LM_2019`** | Final Top-5% | Greedy | 74.4% | 21.9% | 3.27 | 0.0019 | **0.0019** | 0.0312 |
| *(Chemical Shift)* | Final Top-5% | UCB | **75.9%** | 21.9% | 4.02 | 0.0008 | **0.0017** | 0.0312 |
| | Final Top-5% | **UCB-Diverse** | 70.0% | 21.9% | **5.48** | 0.0003 | **0.0008** | 0.0312 |
| | Final Top-1% | **UCB-Diverse** | 85.5% | 21.8% | **9.90** | <0.0001 | **0.0001** | 0.0312 |
| **`YX_2024`** | Final Top-5% | UCB | **45.3%** | 18.7% | 1.17 | 0.0590 | 0.1181 | 0.0625 |
| *(Assay Shift)* | Final Top-5% | **UCB-Diverse** | 45.0% | 18.7% | **1.42** | **0.0336** | 0.1009 | 0.0625 |
| | Final Top-1% | UCB | 43.3% | 10.0% | 2.00 | 0.0111 | **0.0221** | 0.0312 |
| | Final Top-1% | **UCB-Diverse** | **43.3%** | 10.0% | **2.53** | 0.0048 | **0.0144** | 0.0312 |

*Key finding:* While `UCB` achieves slightly higher raw mean recall in some settings, **`UCB-Diverse` consistently yields the largest effect sizes ($d_z$)** by minimizing seed-to-seed variance, making it the most reliable strategy for real-world experimental campaigns.

---

### 3.3 Transfer Learning: Negative Transfer vs. Target-Weighted Warm-Start
Integrating external literature data into Active Learning revealed that the optimal transfer strategy depends fundamentally on the nature of the domain shift.

![Figure 5: Warm-Start vs Cold-Start Active Learning](figures/fig5_warm_vs_cold_al.png)

**Table 2. Warm-Start vs. Cold-Start Active Learning performance at 220 formulations tested (5-seed mean $\pm$ SD).**

| Study (Shift Type) | Strategy | Top-5% Recall (Mean $\pm$ SD) | Top-1% Recall (Mean $\pm$ SD) | Cohen's $d_z$ vs. Cold |
| :--- | :--- | :---: | :---: | :---: |
| **`YX_2024`** | Cold-Start (UCB) | 45.3% $\pm$ 21.5% | 43.3% $\pm$ 18.1% | — |
| *(Assay/Protocol Shift)* | Warm-Start (Naive) | 43.0% $\pm$ 2.2% | **25.0% $\pm$ 0.0%** *(Negative Transfer)* | -0.11 |
| | **Warm-Start (Weighted)** | **63.0% $\pm$ 2.5%** | **61.7% $\pm$ 12.6%** | **+0.77** |
| **`LM_2019`** | Cold-Start (UCB) | 75.9% $\pm$ 12.1% | 89.1% $\pm$ 19.7% | — |
| *(Chemical Domain Shift)* | **Warm-Start (Naive)** | **77.4% $\pm$ 2.4%** | **92.7% $\pm$ 11.9%** | **+0.14** |
| | Warm-Start (Weighted) | 69.6% $\pm$ 18.6% | 89.1% $\pm$ 19.7% | -0.36 |

*Key finding:* Under assay/protocol shift (`YX_2024`), naive pooling causes severe **negative transfer** (Top-1% drops to 25.0%), whereas **50:50 Target-Weighted Warm-Start** rescues performance (+17.7pt Top-5%, +18.4pt Top-1%) and cuts variance nearly 9-fold. Conversely, under pure chemical scaffold shift (`LM_2019`), naive pooling provides the strongest regularization and highest discovery rate (92.7% Top-1%).

---

### 3.4 Interpretable Design Rules & Substructure Attribution
OOF TreeSHAP revealed that **98.9%** of predictive attribution stems from ionizable lipid chemistry (Count-based Morgan FP: **72.1%**, Physicochemical: **15.0%**, MACCS Keys: **11.9%**), while Formulation & Dose contributed **1.1%**—reflecting standardized protocols across studies (median mRNA dose = 0.10 µg [IQR 0.10–0.10]; IL/PEG molar ratio = 14.00 [IQR 14.00–14.00]).

![Figure 3: SHAP Category Attribution and Top-15 Interpretable Features](figures/fig3_shap_design_rules.png)

**Table 3. Statistically significant physicochemical design windows for Top-5% high-expression LNPs.**

| Descriptor | Top-5% Median (IQR) | Bottom-50% Median | FDR $q$-value | Mechanistic Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **LogP** | **12.14** (10.29–13.59) | 10.01 | $1.09 \times 10^{-13}$ | Optimal hydrophobicity drives endosomal membrane insertion. |
| **Rotatable Bonds** | **36.0** (33.3–41.0) | 33.0 | $2.01 \times 10^{-8}$ | Bulky, flexible hydrophobic tails promote cone-shaped $H_{II}$ phase transition. |
| **MW / MR** | **696.2 Da** / **215.8** | 638.0 Da / 193.6 | $< 10^{-8}$ | Optimal molecular volume and polarizability window (~640–830 Da). |
| **Fraction $\text{sp}^3$** | **0.90** (0.86–0.93) | 0.92 | $2.05 \times 10^{-4}$ | Slightly lower saturation reflects ester/unsaturated linkers enhancing membrane fluidity. |

![Figure 4: Top-8 Morgan Fingerprint Substructures](figures/fig4_morgan_substructures.png)

* **Validation of Count-based FP:** `MorganCnt_80` (99.8% prevalence, Positive) exhibits a mean count of **35.05** in Top-5% vs. **27.25** in Bottom-50% lipids, demonstrating that quantitative aliphatic chain repetition—invisible to binary fingerprints—strongly drives potency.
* **Privileged Substructures:** `MorganCnt_401` (1.77 vs. 0.69) and `MorganCnt_416` (1.75 vs. 0.79) are enriched 2.2–2.6-fold in Top-5% formulations.
* **Structural Alert:** `MorganCnt_305` (Negative) is depleted ~14-fold in Top-5% formulations (0.01 vs. 0.14), flagging a motif to avoid during synthesis.

---
![Figure 3S: Top-4 SHAP Dependence Plots](figures/fig3s_shap_dependence_top4.png)
---

## 4. Limitations & Future Work

1. ***In Vitro* to *In Vivo* Translation:** HeLa transfection efficiency does not fully capture *in vivo* organ tropism (e.g., lung/spleen targeting) or immunogenicity/toxicity. Future work will extend this AL framework to **multi-objective optimization** balancing *in vivo* expression and safety profiles.
2. **Joint Structure–Formulation Optimization:** Because formulation ratios were largely fixed in this benchmark, integrating Design of Experiments (DOE) with Active Learning will enable simultaneous optimization of lipid chemistry and helper-lipid/PEG molar ratios.
3. **Automated Domain-Adaptive Weighting:** Developing a meta-learning controller that dynamically interpolates between Naive and Target-Weighted Warm-Start based on measured domain distance (e.g., Tanimoto similarity and early-round residual shift).

---

## 5. Repository Structure & Reproducibility

```text
mrna-lnp-active-learning/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_data_cleaning.ipynb          # Curation, scaling, 1,216-dim features, clustering
│   ├── 02_domain_shift.ipynb           # Random vs. Cluster vs. Zero-Shot evaluation (Fig. 1)
│   ├── 03_active_learning.ipynb        # 4-strategy AL simulation across 5 seeds (Fig. 2)
│   ├── 04_shap_interpretation.ipynb    # OOF TreeSHAP & RDKit substructures (Figs. 3, 3S, 4)
│   └── 05_advanced_validation.ipynb    # Holm/dz stats & Warm-Start vs. Cold-Start (Fig. 5)
├── figures/                            # Publication-ready 300 DPI figures (Figs. 1–5, 3S)
└── results/                            # Quantitative summary CSVs
```

### Quick Start
```bash
git clone [https://github.com/attyyuriko/mrna-lnp-active-learning.git](https://github.com/attyyuriko/mrna-lnp-active-learning.git)
cd mrna-lnp-active-learning
pip install -r requirements.txt
```
Run notebooks sequentially (`01` through `05`) in Google Colab or a local Jupyter environment.
