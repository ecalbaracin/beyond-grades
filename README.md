# Beyond Grades

**Can first-semester records help counselors reach students before they leave school?**

Edward C. Albaracin · Asian Institute of Management · Pillar 5 Capstone Project

The model flagged **228 of 284 recorded dropout cases** in an independent test set. It missed 56 cases and raised 123 false alerts. A school considering this approach would need capacity to review 351 alerts for a cohort of 885 students with similar results.

[Read the report](reports/Edward_Albaracin_Capstone_Journal.pdf) · [Executive briefing](reports/Edward_Albaracin_Capstone_Executive.pdf) · [Technical presentation](reports/Edward_Albaracin_Capstone_Technical.pdf) · [Analysis notebook](notebooks/Edward_Albaracin_Capstone.ipynb)

## What the model predicts

The [Kaggle dataset](https://www.kaggle.com/datasets/thedevastator/higher-education-predictors-of-student-retention) contains 4,424 student records from Portuguese higher education. The original study is Realinho et al. (2022), *Predicting Student Dropout and Academic Success*, Data, 7(11), 146.

The positive class comprises 1,421 students recorded as dropouts. The comparison group includes 2,209 graduates and 794 students still enrolled. Students still enrolled could leave later, so the model predicts recorded status at observation. It cannot establish eventual graduation.

## Why recall came first

Missing a student who needs help may cost the school an opportunity to intervene. During tuning, the analysis favored the highest recall among models with at least 60% precision to limit false alerts. The fallback was the highest F1 score if no model met that minimum.

| Measure | Five-fold cross-validation | Independent test |
|---|---:|---:|
| Dropout recall | 81.44% | 80.28% |
| Dropout precision | 64.04% | 64.96% |
| Accuracy | 79.32% | 79.77% |
| F1 | 0.7166 | 0.7181 |
| ROC-AUC | 0.8718 | 0.8854 |

The [final results](reports/final_evaluation.csv) use a decision threshold of 0.50. Class weighting gives dropout cases three times the training weight of other cases. Treat the scores as screening signals until local calibration has been assessed.

## How the analysis works

1. Split the records into 3,539 training and 885 test observations, preserving the three original outcome proportions with random seed 42.
2. Exclude second-semester information. The final model also excludes debt and tuition payment status because their recording dates are uncertain.
3. Derive the proportion of units passed, the number of unsuccessful units and a flag for zero enrolled units. The flag distinguishes an undefined pass rate, stored as zero, from failing every enrolled unit.
4. Compare a dummy baseline, logistic regression, a decision tree and a random forest. Tune logistic regression and random forest using training folds.
5. Compare all features, L1 selection and principal component analysis. Logistic regression with L1 selection retained 30 interpretable inputs and achieved the highest mean recall of the three variants. The [recall differences](reports/feature_reduction_comparison.csv) were under 0.2 percentage points.
6. Evaluate the selected pipeline on the held-out set. Use SHAP to explain predictions and compare errors by gender and age.

## Reproduce the analysis

Use a fresh Python environment. The saved notebook records Python 3.13.9, scikit-learn 1.7.2 and SHAP 0.54.1. Start in the project folder containing this README.

First, check the saved files with Python's standard library. This verifies the dataset counts, selected feature count and key saved metrics without retraining or loading serialized models.

```bash
python src/check_project.py
```

The [requirements file](requirements.txt) pins the recorded scikit-learn and SHAP versions. The other packages use suggested version ranges because their original versions were unavailable.

To rerun the study, work on a copy. Running all cells replaces the generated dictionary, model files and CSV reports.

```bash
python -m pip install -r requirements.txt
cd notebooks
python -m jupyterlab
```

Open `Edward_Albaracin_Capstone.ipynb`, select the environment you installed the packages in, then restart the kernel and run all cells in order. The notebook reads `../data/dataset.csv`. Compare the result with the table above. Dependency versions can affect the exact results.

To reuse [the final pipeline](models/final_model.joblib), apply the notebook's `engineer_features()` function before prediction and follow the same input-column preparation. Only load joblib files from a trusted source.

## Project files

| Folder | Contents |
|---|---|
| [data](data/) | Kaggle CSV and [data dictionary](data/data_dictionary.csv) |
| [notebooks](notebooks/) | Executed analysis, plots, SHAP explanations and fairness audit |
| [src](src/) | [Project verification script](src/check_project.py) |
| [models](models/) | Four fitted pipelines and [model configuration](models/model_config.json) |
| [reports](reports/) | Report, slides, editable presentation sources, [model comparison](reports/model_comparison.csv) and [selected features](reports/selected_features.csv) |

## What a school should verify before acting

The model missed 28.78% of female dropout cases and 11.03% of male dropout cases. It also missed 29.91% of cases among students aged 17–20, compared with 10.08% among those aged 25 or older. Preserve self-referrals and adviser referrals regardless of a student's score.

Withdrawal dates are unavailable. Some students may already have left when the first semester ended. A local pilot should confirm enrollment at screening, record only information available then and track subsequent withdrawals. Compare alerts privately with routine referrals before authorizing outreach. Restrict access to designated staff and keep scores out of disciplinary, admissions and scholarship decisions.

This retrospective study cannot establish whether outreach improves retention or saves money. The executive briefing uses illustrative staffing and financial assumptions.

## AI assistance

ChatGPT (OpenAI) assisted with conceptual explanations, code, troubleshooting, interpretation and documentation. Edward C. Albaracin ran the analyses, reviewed the outputs and takes responsibility for the project decisions and conclusions.
