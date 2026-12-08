# Public data and dictionaries

## UCI Cleveland Heart Disease

Janosi, A., Steinbrunn, W., Pfisterer, M., and Detrano, R. (1989). Heart Disease. CC BY 4.0. The study uses the processed Cleveland cohort from the UCI ZIP and adapts its ordinal endpoint into binary status. Both experiment outputs record the same source SHA-256. [Repository and full dictionary](https://doi.org/10.24432/C52P4X)

| Field | Meaning and use |
| --- | --- |
| age | Age in years. Numeric feature and fixed age-band dimension. |
| sex | Recorded female (0) or male (1). Categorical feature with limited demographic coverage. |
| cp | Chest pain type. 1 typical angina, 2 atypical, 3 non-anginal, 4 asymptomatic. |
| trestbps | Resting systolic blood pressure on admission, mm Hg. |
| chol | Serum cholesterol, mg/dL. |
| fbs | Fasting blood sugar above 120 mg/dL, binary. |
| restecg | Resting ECG category, codes 0–2. |
| thalach | Maximum exercise heart rate, beats per minute. |
| exang | Exercise-induced angina, binary. |
| oldpeak | Exercise-induced ST depression relative to rest. |
| slope | Exercise ST slope, codes 1–3. |
| ca | Number of major vessels visualized. Excluded from modeling, used for imputation demonstration. |
| thal | Thallium stress test code. Excluded from modeling. |
| num | Angiographic outcome code. The binary outcome combines codes 1–4 against code 0. |

## CDC NHANES 2017–2018 demographics

The Module 0 notebook validates and summarizes 9,254 public interview-sample records. `SEQN` identifies a survey respondent, `RIDAGEYR` is age, `RIAGENDR` is recorded gender, `WTINT2YR` is the interview weight, and `SDMVSTRA` and `SDMVPSU` encode the masked design. The age bars are unweighted sample counts. Any population analysis would need the weights appropriate to its measurements and design-aware variance estimation. Cleveland and NHANES have distinct sampling frames and are never joined. [CDC demographics file](https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/DEMO_J.htm)

The application also retains its existing published CDC PLACES aggregates. These county estimates remain in the population page and serve no role as individual-level transactions.
