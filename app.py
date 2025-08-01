import streamlit as st
import joblib
import pandas as pd

# CSS styles injected here for colors, hover animations, and clean UI
st.markdown("""
<style>
/* Background and font */
body {
    background: #f0f4f8;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    color: #333333;
    margin: 0;
    padding: 0;
}

/* Container style for main content */
main.css-k1vhr4.egzxvld2 {
    background: white;
    border-radius: 15px;
    padding: 40px 30px;
    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.1);
}

/* Title style */
h1 {
    color: #1f2937;  /* dark slate */
    font-weight: 800;
    text-align: center;
    margin-bottom: 30px;
    letter-spacing: 1.5px;
}

/* Button style with smooth hover */
.stButton>button {
    background-color: #2563eb; /* blue-600 */
    color: white;
    font-weight: 700;
    border-radius: 10px;
    padding: 14px 28px;
    font-size: 16px;
    border: none;
    box-shadow: 0 5px 15px rgba(37, 99, 235, 0.4);
    transition: background-color 0.3s ease, transform 0.2s ease, box-shadow 0.3s ease;
}

.stButton>button:hover {
    background-color: #1e40af; /* blue-800 */
    cursor: pointer;
    transform: scale(1.05);
    box-shadow: 0 8px 25px rgba(30, 64, 175, 0.6);
}

/* Input fields and sliders */
.css-1aumxhk {
    border-radius: 8px !important;
    border: 2px solid #d1d5db !important; /* gray-300 */
    padding: 12px !important;
    font-size: 16px !important;
    background: #f9fafb !important;
    color: #1f2937 !important;
    transition: border-color 0.3s ease;
    box-shadow: none !important;
}

.css-1aumxhk:focus {
    border-color: #2563eb !important; /* blue-600 */
    box-shadow: 0 0 8px #2563eb !important;
    outline: none !important;
}

/* Spacing between inputs */
.css-1n76uvr {
    margin-bottom: 20px !important;
}

/* Input labels */
.css-14xtw13 {
    color: #374151 !important; /* gray-700 */
    font-weight: 600;
    font-size: 15px !important;
    margin-bottom: 6px !important;
}

/* Prediction text */
.stMarkdown h3 {
    color: #2563eb;
    font-weight: 700;
    text-align: center;
    margin-top: 30px;
}

/* Confidence and tips styling */
.stMarkdown strong {
    color: #1e40af;
}

.stMarkdown ul {
    list-style-type: disc;
    padding-left: 20px;
    color: #374151; /* gray-700 */
    font-weight: 500;
    font-size: 15px;
    margin-top: 15px;
}
</style>
""", unsafe_allow_html=True)

# Load your trained model (ensure this .joblib file is in the same directory)
model = joblib.load('best_student_model_college.joblib')

def predict(features):
    features_df = pd.DataFrame([features])
    pred = model.predict(features_df)[0]
    proba = model.predict_proba(features_df)[0][1]
    return pred, proba

def main():
    st.title("College Student Performance Predictor")
    st.write("Enter your details below to predict whether you will pass or fail this semester.")

    studytime = st.slider("Average daily study hours", 1, 7, 3)
    failures = st.number_input("Number of subjects failed before", 0, 20, 0)
    absences = st.number_input("Number of classes skipped this semester", 0, 30, 0)
    age = st.slider("Your age", 16, 30, 20)
    goout = st.slider("Social life rating (1=low, 5=high)", 1, 5, 3)
    dalc = st.slider("Workday alcohol consumption (1=low, 5=high)", 1, 5, 1)
    walc = st.slider("Weekend partying frequency (1=low, 5=high)", 1, 5, 1)

    if st.button("Predict"):
        features = {
            'studytime': studytime,
            'failures': failures,
            'absences': absences,
            'age': age,
            'goout': goout,
            'Dalc': dalc,
            'Walc': walc
        }
        pred, proba = predict(features)
        status = "Pass" if pred == 1 else "Fail"

        st.markdown(f"### Prediction: You are likely to **{status}** this semester.")
        st.markdown(f"**Confidence:** {proba*100:.2f}% chance of passing.")

        # Tips to improve performance
        tips = []
        if studytime < 3:
            tips.append("Try to study at least 3 hours daily to improve your chances.")
        if failures > 0:
            tips.append("Review your failed subjects and seek help if needed.")
        if absences > 5:
            tips.append("Avoid skipping classes to keep up with your studies.")
        if walc > 3:
            tips.append("Consider reducing weekend partying for better focus.")
        if not tips:
            tips.append("Keep up the good work!")

        st.markdown("### Tips to improve your performance:")
        for tip in tips:
            st.markdown(f"- {tip}")

if __name__ == "__main__":
    main()
