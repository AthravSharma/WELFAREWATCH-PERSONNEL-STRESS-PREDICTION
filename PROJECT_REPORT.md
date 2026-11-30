# WelfareWatch: Personnel Stress Prediction using Supervised Machine Learning

## 1. Abstract
WelfareWatch is an educational employee stress screening system. It uses supervised machine learning to
classify stress as Low, Medium or High from eight workplace and lifestyle factors: age, working hours,
sleep hours, workload, work pressure, job satisfaction, physical activity and work-life balance. Four
classifiers (Decision Tree, Random Forest, Logistic Regression and K-Nearest Neighbors) were trained on a
synthetic labelled dataset of 1,000 records using an 80:20 split inside leakage-safe preprocessing
pipelines. On 200 unseen test records, accuracy ranged from 71.5% to 77.5%, with KNN highest. A Streamlit
dashboard offers prediction, analytics, dataset exploration and model comparison. The tool is not a
medical diagnosis.

## 2. Introduction
Work stress affects health, attendance and performance. Organisations collect information about working
hours, sleep and satisfaction, but reviewing it by hand is slow. Machine learning can learn patterns from
labelled examples and apply them to new cases, which makes it a natural fit for a screening aid.

## 3. Problem Statement
Given an employee's workplace and lifestyle factors, predict whether their stress level is Low, Medium or
High. This is a multi-class classification problem solved with supervised learning.

## 4. Objectives
1. Prepare a labelled dataset with logically consistent features.
2. Preprocess the data (missing values, encoding, scaling) without data leakage.
3. Train and compare four supervised classifiers.
4. Evaluate them with accuracy, precision, recall, F1-score and confusion matrices.
5. Build an interactive dashboard that predicts using the trained models.

## 5. Existing System
Stress is usually assessed through questionnaires scored by hand, occasional HR conversations or
spreadsheets. These are slow, subjective, hard to compare across many employees and give no instant
feedback.

## 6. Proposed System
WelfareWatch trains models once on labelled data and then gives an instant prediction, a confidence value
and general suggestions for any new set of inputs. It also provides charts of how each factor relates to
stress and a transparent comparison of the four algorithms.

## 7. Supervised Learning Concepts
- **Features (X):** the eight input columns.
- **Target (y):** `Stress_Level`, the known label.
- **Training:** the algorithm studies labelled examples (800 rows) to find patterns linking X to y.
- **Testing:** the trained model predicts 200 rows it never saw; the predictions are compared with the true labels.
- **Prediction:** for a new person, the model applies the learned patterns to output a label and class probabilities.
- **Overfitting:** memorising training data instead of learning general patterns; the test set and cross-validation detect it.
- **Data leakage:** letting information from the test set influence training; avoided by fitting preprocessing inside the pipeline on training data only.

## 8. Dataset Description
A suitable public employee stress dataset could not be downloaded in the build environment (no internet),
so a **synthetic dataset** was generated (`src/data_preprocessing.py`, seed 42). It has 1,000 records and
is clearly identified as synthetic in the app and in `data/DATASET_INFO.md`.

| Feature | Meaning | Type |
|---|---|---|
| Age | Years, 21 to 60 | Numeric |
| Working_Hours | Hours worked per day, 4 to 14 | Numeric |
| Sleep_Hours | Hours slept per night, 4 to 9.5 | Numeric |
| Workload | 1 (light) to 10 (overwhelming) | Numeric |
| Work_Pressure | 1 (none) to 10 (extreme) | Numeric |
| Job_Satisfaction | 1 (low) to 10 (high) | Numeric |
| Physical_Activity | Low, Moderate, High | Categorical |
| Work_Life_Balance | Poor, Average, Good | Categorical |
| Stress_Level | Low, Medium, High (target) | Categorical |

**Generation logic.** Longer working hours reduce sleep, raise workload, raise pressure, lower satisfaction
and worsen work-life balance. A weighted stress score is built from all factors (more hours, workload and
pressure raise it; more sleep, satisfaction, activity and balance lower it) and random noise is added. The
score is cut at the 35th and 70th percentiles into Low (350), Medium (350) and High (300) records. About
2% of values in five columns are blanked to represent real survey gaps.

Because the labels come from a rule plus noise, this data shows that the method works; it does not describe
real employees.

## 9. System Architecture
```
stress_dataset.csv -> split 80:20 -> [Pipeline: impute -> encode -> scale -> classifier] -> fit on train
                                                                             |-> evaluate on test -> metrics.json
                                                                             |-> save .joblib
Streamlit app.py -> loads .joblib + metrics.json -> prediction form, charts, history, CSV export
```

## 10. Algorithms Used
- **Decision Tree** (max depth 5): a flowchart of yes/no questions on feature values (Quinlan, 1986).
- **Random Forest** (200 trees, max depth 8): many trees trained on random samples that vote (Breiman, 2001).
- **Logistic Regression** (max 1000 iterations): learns a weight per feature and converts the weighted sum to class probabilities.
- **K-Nearest Neighbors** (k = 7): finds the 7 most similar training employees and takes the majority label (Cover and Hart, 1967).

## 11. Methodology
1. Load or generate the dataset. 2. Split 80:20 with stratification and `random_state=42`.
3. Build a pipeline for each algorithm. 4. Run 5-fold cross-validation on the training set only.
5. Fit on the training set. 6. Evaluate once on the test set. 7. Pick the best model by test accuracy
(F1-score breaks ties). 8. Save every pipeline with Joblib and all results to `metrics.json`.

## 12. Data Preprocessing
- **Missing values:** numeric columns use the median; categorical columns use the most frequent value.
- **Encoding:** ordinal encoding with a fixed order (Low < Moderate < High; Poor < Average < Good).
- **Scaling:** standardisation (mean 0, spread 1), which matters for KNN and Logistic Regression.
- **No leakage:** every step is inside the scikit-learn `Pipeline`, so its statistics are learned from training rows only. A test in `tests/test_project.py` confirms this.

## 13. Implementation
| File | Role |
|---|---|
| `src/config.py` | Paths, feature lists, labels, descriptions |
| `src/data_preprocessing.py` | Dataset generation/loading, preprocessing pipeline, split |
| `src/train_model.py` | Cross-validation, training, evaluation, saving |
| `src/evaluation.py` | Metrics, best-model choice, figures |
| `src/prediction.py` | Model loading, prediction, validation, explanations |
| `app.py` | Streamlit dashboard |
| `tests/test_project.py` | 35 automated checks |

## 14. Frontend Design
The dashboard uses a dark navy sidebar, teal accents, white rounded cards on a light grey background and
the Plus Jakarta Sans typeface, applied through custom CSS. It has six pages: Home Dashboard, Stress
Prediction, Employee Analytics, Dataset Explorer, Model Performance and About. Results are colour coded
(green Low, orange Medium, red High). The prediction form validates input (for example work plus sleep
cannot exceed 24 hours), shows a loading indicator, and stores each prediction in session-state history
that can be downloaded as CSV. All charts are interactive Plotly figures.

## 15. Results and Evaluation
Test set: 200 records. Precision, recall and F1-score are macro averages. These figures come from
`python -m src.train_model` (seed 42, scikit-learn 1.9.1); they are read from `models/metrics.json` by the app.

| Algorithm | Accuracy | Precision | Recall | F1-score | 5-fold CV accuracy (train) |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 0.715 | 0.744 | 0.715 | 0.723 | 0.650 |
| Random Forest | 0.765 | 0.781 | 0.770 | 0.771 | 0.729 |
| Logistic Regression | 0.760 | 0.774 | 0.764 | 0.766 | 0.750 |
| KNN | 0.775 | 0.777 | 0.779 | 0.777 | 0.721 |

Confusion matrices (rows actual, columns predicted; order Low, Medium, High):
- Decision Tree: [[48, 22, 0], [9, 52, 9], [1, 16, 43]]
- Random Forest: [[49, 21, 0], [7, 52, 11], [0, 8, 52]]
- Logistic Regression: [[51, 19, 0], [8, 51, 11], [0, 10, 50]]
- KNN: [[56, 14, 0], [8, 47, 15], [0, 8, 52]]

**Discussion.** KNN scored highest on the test set (77.5%). The gap to Random Forest (76.5%) and Logistic
Regression (76.0%) is 2 to 3 test records out of 200, so these three should be treated as similar. Logistic
Regression had the highest cross-validation accuracy (75.0%) and the lowest spread, which suggests it is the
most stable. The Decision Tree was weakest on both measures. In every model, most mistakes are between
neighbouring levels (Low versus Medium, Medium versus High); confusing Low with High is rare (zero or one
case), which is sensible. Results from a single 200-row test set carry uncertainty.

## 16. Limitations
- The dataset is synthetic; real-world accuracy is unknown.
- Labels follow a rule plus noise, so they are not clinical assessments.
- Only eight self-reported style factors are used.
- Small test set (200 rows) gives uncertain rankings.
- Hyperparameters were set by hand, not tuned.
- Prediction history lives only in the browser session.
- This is not a medical diagnosis.

## 17. Future Scope
Use a real, consented well-being survey; tune hyperparameters with grid search; add feature-importance or
SHAP explanations; add more factors; store history in a database; add team-level reporting and privacy controls.

## 18. Conclusion
The project shows a complete supervised learning workflow: labelled data, leakage-safe preprocessing, four
algorithms, honest evaluation and an interactive dashboard connected to the trained models. All four
algorithms learned meaningful patterns from the synthetic data (71.5% to 77.5% test accuracy), and KNN
performed best on the test set. Using real data would be the key next step before drawing any real-world conclusions.

## 19. References
1. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
2. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5-32.
3. Quinlan, J. R. (1986). Induction of decision trees. *Machine Learning*, 1(1), 81-106.
4. Cover, T. and Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21-27.
5. Hastie, T., Tibshirani, R. and Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
6. Streamlit documentation: https://docs.streamlit.io
7. Plotly Python documentation: https://plotly.com/python/
8. scikit-learn user guide: https://scikit-learn.org/stable/user_guide.html
