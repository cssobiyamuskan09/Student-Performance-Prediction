import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")
st.title("🎓 Student Performance Prediction")
st.write("Enter the student's details to predict the final grade (G3).")

@st.cache_resource
def load_files():
    model = joblib.load("student_performance_model.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, feature_columns

try:
    model, feature_columns = load_files()
except FileNotFoundError:
    st.error(
        "Model files are missing. Keep student_performance_model.pkl and "
        "feature_columns.pkl in the same folder as app.py."
    )
    st.stop()

with st.form("student_details"):
    st.subheader("Student details")

    c1, c2 = st.columns(2)

    with c1:
        school = st.selectbox("School", ["GP", "MS"])
        sex = st.selectbox("Sex", ["F", "M"])
        age = st.number_input("Age", min_value=15, max_value=22, value=17)
        address = st.selectbox("Address", ["U", "R"])
        famsize = st.selectbox("Family size", ["GT3", "LE3"])
        Pstatus = st.selectbox("Parent status", ["T", "A"])
        Medu = st.selectbox("Mother's education (Medu)", [0, 1, 2, 3, 4])
        Fedu = st.selectbox("Father's education (Fedu)", [0, 1, 2, 3, 4])
        Mjob = st.selectbox("Mother's job", ["teacher", "health", "services", "at_home", "other"])
        Fjob = st.selectbox("Father's job", ["teacher", "health", "services", "at_home", "other"])
        reason = st.selectbox("Reason for choosing school", ["home", "reputation", "course", "other"])
        guardian = st.selectbox("Guardian", ["mother", "father", "other"])
        traveltime = st.selectbox("Travel time", [1, 2, 3, 4])
        studytime = st.selectbox("Weekly study time", [1, 2, 3, 4])
        failures = st.selectbox("Past class failures", [0, 1, 2, 3])

    with c2:
        schoolsup = st.selectbox("Extra educational support", ["yes", "no"])
        famsup = st.selectbox("Family educational support", ["yes", "no"])
        paid = st.selectbox("Extra paid classes", ["yes", "no"])
        activities = st.selectbox("Extracurricular activities", ["yes", "no"])
        nursery = st.selectbox("Attended nursery school", ["yes", "no"])
        higher = st.selectbox("Wants higher education", ["yes", "no"])
        internet = st.selectbox("Internet access at home", ["yes", "no"])
        romantic = st.selectbox("In a romantic relationship", ["yes", "no"])
        famrel = st.selectbox("Family relationship quality", [1, 2, 3, 4, 5])
        freetime = st.selectbox("Free time after school", [1, 2, 3, 4, 5])
        goout = st.selectbox("Going out with friends", [1, 2, 3, 4, 5])
        Dalc = st.selectbox("Workday alcohol consumption (Dalc)", [1, 2, 3, 4, 5])
        Walc = st.selectbox("Weekend alcohol consumption (Walc)", [1, 2, 3, 4, 5])
        health = st.selectbox("Health status", [1, 2, 3, 4, 5])
        absences = st.number_input("Number of school absences", min_value=0, max_value=100, value=0)
        G1 = st.number_input("First-period grade (G1)", min_value=0, max_value=20, value=10)
        G2 = st.number_input("Second-period grade (G2)", min_value=0, max_value=20, value=10)

    submitted = st.form_submit_button("Predict final grade")

if submitted:
    student = pd.DataFrame([{
        "school": school, "sex": sex, "age": age, "address": address,
        "famsize": famsize, "Pstatus": Pstatus, "Medu": Medu, "Fedu": Fedu,
        "Mjob": Mjob, "Fjob": Fjob, "reason": reason, "guardian": guardian,
        "traveltime": traveltime, "studytime": studytime, "failures": failures,
        "schoolsup": schoolsup, "famsup": famsup, "paid": paid,
        "activities": activities, "nursery": nursery, "higher": higher,
        "internet": internet, "romantic": romantic, "famrel": famrel,
        "freetime": freetime, "goout": goout, "Dalc": Dalc, "Walc": Walc,
        "health": health, "absences": absences, "G1": G1, "G2": G2
    }])

    encoded = pd.get_dummies(student, drop_first=True)
    encoded = encoded.reindex(columns=feature_columns, fill_value=0)
    prediction = float(model.predict(encoded)[0])
    prediction = max(0.0, min(20.0, prediction))

    st.success(f"Predicted final grade (G3): {prediction:.2f} / 20")
    st.caption("This is an estimate based on the trained model, not an official grade.")
