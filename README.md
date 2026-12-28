# From Rule-Based Maintenance to Cost-Sensitive AI

**Developing a Machine Failure Prediction System Guided by ISO/IEC 42001**

Carissa Oandasan · M1534229 · AI and Intelligent Management · Track D + A

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/oandasancarissa-blip/machine-failure-prediction/blob/main/M1534229-Working-Prototype.ipynb)

**Repository:** https://github.com/oandasancarissa-blip/machine-failure-prediction

---

## 1. Overview

Many factories still rely on a single fixed rule to warn about machine failures, such as "sound the alarm when tool wear passes a limit." One rule watches one reading, so it misses failures caused by several signals together.

This project replaces that fixed rule with a **Random Forest** model that reads five sensor readings together and gives a probability of failure. The alarm level **τ\*** is chosen by the **lowest total cost of mistakes**, not by accuracy, because a missed failure costs far more than a false alarm. Three **ISO/IEC 42001 guardrails** and **SHAP** explanations keep an engineer in control of every final decision.

## 2. Dataset

| Item | Detail |
|---|---|
| Name | AI4I 2020 Predictive Maintenance Dataset |
| Source | UCI Machine Learning Repository, dataset id 601 (Matzka, 2020) |
| Size | 10,000 records, 339 failures (3.4%) |
| Inputs (5) | Air temperature (K), process temperature (K), rotational speed (rpm), torque (Nm), tool wear (min) |
| Target | Machine failure (0 = OK, 1 = failed) |
| Excluded | TWF, HDF, PWF, OSF, RNF (failure-type labels that reveal the answer: data leakage) |

The data is public and synthetic, so no company or personal data is used.

## 3. How to run

1. Click the **Open In Colab** button at the top of this page (or open `M1534229-Working-Prototype.ipynb` in Google Colab).
2. Click **Runtime → Run all** (on iPad: **☰ → Runtime → Run all**). If a warning appears, click **Run anyway**.
3. Wait about 2–3 minutes. Every step prints its results.

No setup is needed: the notebook installs `ucimlrepo` and `shap` and downloads the data automatically. The random seed is fixed at **42**, so the results are the same on every run (except the live demo, which picks new machines each time).

## 4. What each step does

| Step | What it does |
|---|---|
| 1 | Loads AI4I 2020, removes leakage columns, and splits the data **first**: 70% train / 15% validation / 15% test (stratified, seed 42) |
| 2 | Builds three methods: the **fixed rule** (tool wear > 200 min), a **Random Forest** (300 trees, balanced class weights) and an **Isolation Forest** (anomaly check trained on normal machines only) |
| 3 | Finds **τ\*** on the validation set by minimising *110,000 × missed failures + 5,500 × false alarms*, then compares all methods **once** on the unseen test set |
| 4 | Uses **SHAP** to explain why the model raised an alarm for one machine |
| 5 | Calculates **ROI, payback and NPV** (9 scenarios), runs the **three guardrails** and a **fairness check**, and runs the **live demo** on unseen test machines |

## 5. Results (test set: 1,500 machines, 51 failures)

| Method | Recall | Precision | F1 | PR-AUC | Caught | Missed | False alarms | Total cost (NT$) | vs. fixed rule |
|---|---|---|---|---|---|---|---|---|---|
| Fixed rule (tool wear > 200) | 0.353 | 0.135 | 0.196 | n/a | 18 | 33 | 115 | 4,262,500 | — |
| Isolation Forest (level 0.5) | 0.608 | 0.116 | 0.195 | 0.136 | 31 | 20 | 236 | 3,498,000 | −18% |
| Random Forest (default 0.5) | 0.627 | 0.914 | 0.744 | 0.858 | 32 | 19 | 3 | 2,106,500 | −51% |
| **Random Forest (τ\* = 0.15)** | **0.922** | 0.511 | 0.657 | 0.858 | **47** | **4** | 45 | **687,500** | **−84%** |

**Key finding:** the cost-sensitive Random Forest caught **47 of 51** failures, compared with **18** for the fixed rule, and lowered the total cost of mistakes by **84%**.

**Choosing τ\*:** the lowest validation cost (NT$1,518,000) was at **τ\* = 0.15**, well below the default 0.5, because a missed failure costs 20 times more than a false alarm.

**SHAP example (Step 4):** a test machine with rotational speed 2,737 rpm and torque 8.8 Nm received a failure probability of 0.95. The SHAP chart in the notebook shows which readings pushed this risk up.

## 6. Financial analysis (simulation)

| Item | Value |
|---|---|
| Missed failures | 33 (fixed rule) → 4 (AI) |
| False alarms | 115 (fixed rule) → 45 (AI) |
| Savings per year (base case) | NT$3,575,000 |
| Payback | about 1 month |

**NPV over 5 years (NT$ million):**

| Discount rate | Low costs | Base | High costs |
|---|---|---|---|
| 6% | 5.41 | 14.76 | 37.57 |
| 10% | 4.84 | 13.25 | 33.78 |
| 15% | 4.25 | 11.68 | 29.84 |

The NPV is positive in all nine scenarios.

### Assumptions (not measured results)

- **Cost of a missed failure:** NT$110,000 (repair NT$30,000 + 8 hours of downtime × NT$10,000 per hour)
- **Cost of a false alarm:** NT$5,500 (engineer check NT$500 + 30-minute pause NT$5,000)
- **Low / high cost cases:** NT$40,000 / 2,800 and NT$290,000 / 8,300
- **Investment:** NT$300,000, one time
- **Volume:** the 1,500 test records are assumed to equal **one year of production**

The ROI is a simulation. It shows what the method could achieve under these assumptions, not a guaranteed result for a real factory.

## 7. ISO/IEC 42001 guardrails

| Tier | When | What it does |
|---|---|---|
| 1. Input check | Before prediction | Flags missing or out-of-range readings; no prediction from bad data |
| 2. Human review | During prediction | Predictions within ±0.10 of τ\* go to an engineer, with SHAP reasons |
| 3. Drift monitor + fallback | After deployment | If any sensor's average shifts by more than 0.5 standard deviations, the system falls back to the fixed rule |

**Drift check on the test set:** no drift detected.

**Fairness check (Recall by product type):** H = 1.000, L = 0.903, M = 0.944. The model catches most failures for all three product types.

## 8. Limitations

- AI4I 2020 is **synthetic** data; results on a real production line may differ.
- The test set has only **51 failures**, so small changes in counts move the percentages noticeably.
- All costs and the yearly volume are **assumptions**.
- The fixed rule uses only tool wear; other rule designs could perform better.

## 9. AI usage

Generative AI tools were used as permitted by the course guidelines (Section 4). Tools, versions, purposes, key prompts and the corrections I made are recorded in the **AI Usage & Verification Log** at the end of the notebook and in the final report.

## 10. References

- Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset.* UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/601
- Course materials: AI and Intelligent Management, Chapters 1–6 and Final Project Guidelines.
