import streamlit as st

from anatomy_component import CHEST_OPTIONS, MODULES, anatomy_view, heart_controls
from reports import SIMULATION_NOTICE, simulation_pdf


def show_result(module, inputs, score):
    st.metric("Simulation points", score)
    st.download_button(
        "Download educational worksheet", simulation_pdf(module, inputs, score),
        file_name=f"{module.lower()}-worksheet.pdf", mime="application/pdf", on_click="ignore",
    )


def brain():
    labels = (
        "Headache", "Blurred vision", "Confusion", "Numbness", "Speech difficulty",
        "Sleep disturbance", "Family history of brain disease",
    )
    with st.form("brain"):
        inputs = {label: st.checkbox(label) for label in labels}
        submitted = st.form_submit_button("Run educational simulation")
    if submitted:
        st.caption("Each selected scenario characteristic adds one point.")
        show_result("Brain", inputs, sum(inputs.values()))


def heart():
    heart_controls()
    with st.form("heart"):
        st.caption("Review the worksheet values and choose the remaining fictional inputs.")
        with st.expander("Worksheet vitals and accessible input controls"):
            cp = st.radio("Chest Pain Type", CHEST_OPTIONS, key="worksheet_cp")
            bp = st.slider("Resting Systolic BP (mmHg)", 80, 200, 120, key="worksheet_bp")
            chol = st.slider("Cholesterol (mg/dL)", 100, 400, 210, key="worksheet_chol")
            hr = st.slider("Resting Heart Rate (bpm)", 40, 200, 75, key="worksheet_hr")
        fbs = st.radio("Fasting Blood Sugar > 120 mg/dL?", ["No", "Yes"]) == "Yes"
        restecg = st.radio("ECG Results", ["Normal", "ST-T Abnormality", "LV Hypertrophy"])
        exang = st.radio("Exercise-induced Angina?", ["No", "Yes"]) == "Yes"
        oldpeak = st.slider("Oldpeak (ST depression)", 0.0, 6.0, 1.0)
        slope = st.radio("Slope of ST segment", ["Upsloping", "Flat", "Downsloping"])
        submitted = st.form_submit_button("Run educational simulation")
    if submitted:
        inputs = {
            "Chest Pain": cp, "Systolic BP (mmHg)": bp, "Cholesterol": chol,
            "FBS > 120": fbs, "RestECG": restecg, "Heart Rate": hr,
            "Exercise Angina": exang, "Oldpeak": oldpeak, "ST Slope": slope
        }

        score = 0
        if cp in ["Typical Angina", "Atypical Angina"]:
            score += 2
        if bp > 140:
            score += 1
        if chol > 240:
            score += 1
        if fbs:
            score += 1
        if restecg != "Normal":
            score += 1
        if hr < 60 or hr > 100:
            score += 1
        if exang:
            score += 2
        if oldpeak >= 2:
            score += 1
        if slope == "Flat" or slope == "Downsloping":
            score += 1
        show_result("Heart", inputs, score)


def lungs():
    with st.form("lungs"):
        cough = st.radio("Persistent Cough?", ["No", "Yes"]) == "Yes"
        breathless = st.radio("Shortness of Breath?", ["No", "Yes"]) == "Yes"
        wheeze = st.radio("Wheezing or Noisy Breathing?", ["No", "Yes"]) == "Yes"
        chest_tight = st.radio("Chest Tightness or Pain?", ["No", "Yes"]) == "Yes"
        fatigue = st.radio("Easily Fatigued or Tired?", ["No", "Yes"]) == "Yes"
        smoker = st.radio("Current or Ex-Smoker?", ["No", "Yes"]) == "Yes"
        exposure = st.radio("Exposure to Dust/Chemicals?", ["No", "Yes"]) == "Yes"

        spo2 = st.slider("SpO2 (Oxygen Saturation %)", 80, 100, 96)
        resp_rate = st.slider("Respiratory Rate (breaths/min)", 10, 40, 16)
        hr = st.slider("Heart Rate (bpm)", 40, 140, 75)
        submitted = st.form_submit_button("Run educational simulation")
    if submitted:
        inputs = {
            "Cough": cough, "Breathless": breathless, "Wheezing": wheeze,
            "Chest Tightness": chest_tight, "Fatigue": fatigue, "Smoker": smoker,
            "Pollutant Exposure": exposure, "SpO2": spo2, "Respiratory Rate": resp_rate, "Heart Rate": hr
        }

        score = sum([cough, breathless, wheeze, chest_tight, fatigue, smoker, exposure])
        if spo2 < 93:
            score += 2
        if resp_rate > 20:
            score += 1
        if hr > 100:
            score += 1
        show_result("Lungs", inputs, score)


def liver():
    with st.form("liver"):
        fatigue = st.radio("Chronic Fatigue?", ["No", "Yes"]) == "Yes"
        jaundice = st.radio("Yellowing of Eyes/Skin (Jaundice)?", ["No", "Yes"]) == "Yes"
        nausea = st.radio("Nausea or Vomiting?", ["No", "Yes"]) == "Yes"
        swelling = st.radio("Abdominal Swelling?", ["No", "Yes"]) == "Yes"
        alcohol = st.radio("Frequent Alcohol Consumption?", ["No", "Yes"]) == "Yes"

        alt = st.slider("ALT (U/L)", 0, 200, 30)
        ast = st.slider("AST (U/L)", 0, 200, 25)
        bilirubin = st.slider("Bilirubin (mg/dL)", 0.0, 5.0, 0.8)
        albumin = st.slider("Albumin (g/dL)", 2.0, 5.5, 4.0)
        submitted = st.form_submit_button("Run educational simulation")
    if submitted:
        inputs = {
            "Fatigue": fatigue, "Jaundice": jaundice,
            "Nausea": nausea, "Swelling": swelling, "Alcohol": alcohol,
            "ALT": alt, "AST": ast, "Bilirubin": bilirubin, "Albumin": albumin
        }

        score = sum([fatigue, jaundice, nausea, swelling, alcohol])
        if alt > 50 or ast > 50:
            score += 2
        if bilirubin > 1.2:
            score += 2
        if albumin < 3.5:
            score += 1
        show_result("Liver", inputs, score)


def kidney():
    with st.form("kidney"):
        urinate = st.radio("Frequent/Painful Urination?", ["No", "Yes"]) == "Yes"
        swelling = st.radio("Swelling in legs/feet?", ["No", "Yes"]) == "Yes"
        blood_urine = st.radio("Blood in Urine?", ["No", "Yes"]) == "Yes"
        fatigue = st.radio("Chronic Fatigue?", ["No", "Yes"]) == "Yes"

        creatinine = st.slider("Creatinine (mg/dL)", 0.5, 5.0, 1.0)
        bun = st.slider("BUN (mg/dL)", 5, 80, 18)
        gfr = st.slider("Estimated GFR (mL/min/1.73m²)", 10, 120, 90)
        albuminuria = st.radio("Albumin in Urine?", ["No", "Yes"]) == "Yes"
        submitted = st.form_submit_button("Run educational simulation")
    if submitted:
        inputs = {
            "Urination Issues": urinate,
            "Swelling": swelling, "Hematuria": blood_urine, "Fatigue": fatigue,
            "Creatinine": creatinine, "BUN": bun, "GFR": gfr, "Albuminuria": albuminuria
        }

        score = sum([urinate, swelling, blood_urine, fatigue, albuminuria])
        if creatinine > 1.3:
            score += 2
        if bun > 30:
            score += 1
        if gfr < 60:
            score += 2
        show_result("Kidney", inputs, score)


def diabetes():
    with st.form("diabetes"):
        thirsty = st.radio("Increased Thirst?", ["No", "Yes"]) == "Yes"
        frequent_urine = st.radio("Frequent Urination?", ["No", "Yes"]) == "Yes"
        weight_loss = st.radio("Unexplained Weight Loss?", ["No", "Yes"]) == "Yes"
        tired = st.radio("Fatigue or Blurry Vision?", ["No", "Yes"]) == "Yes"
        family_history = st.radio("Family History of Diabetes?", ["No", "Yes"]) == "Yes"

        fbs = st.slider("Fasting Blood Sugar (mg/dL)", 70, 300, 110)
        ppbs = st.slider("Postprandial Blood Sugar (mg/dL)", 100, 400, 160)
        hba1c = st.slider("HbA1c (%)", 4.5, 15.0, 6.0)
        submitted = st.form_submit_button("Run educational simulation")
    if submitted:
        inputs = {
            "Thirst": thirsty, "Frequent Urination": frequent_urine,
            "Weight Loss": weight_loss, "Fatigue": tired, "Family History": family_history,
            "FBS": fbs, "PPBS": ppbs, "HbA1c": hba1c
        }

        score = sum([thirsty, frequent_urine, weight_loss, tired, family_history])
        if fbs > 126:
            score += 2
        if ppbs > 200:
            score += 1
        if hba1c >= 6.5:
            score += 2
        show_result("Diabetes", inputs, score)


VIEWS = dict(zip(MODULES, (heart, brain, lungs, liver, kidney, diabetes)))


def simulation_page():
    module = st.sidebar.selectbox("Health module", MODULES, key="health_module")
    st.header(f"{module} education")
    st.info(SIMULATION_NOTICE)
    anatomy_view(module)
    VIEWS[module]()
