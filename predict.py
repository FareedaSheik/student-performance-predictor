import joblib
import pandas as pd

model = joblib.load('best_student_model_college.joblib')

def get_int_input(prompt, min_val=None, max_val=None):
    while True:
        try:
            val = int(input(prompt))
            if (min_val is not None and val < min_val) or (max_val is not None and val > max_val):
                print(f"Please enter a number between {min_val} and {max_val}.")
                continue
            return val
        except ValueError:
            print("Invalid input. Please enter a valid integer.")

def give_tips(study_hours, failed_subjects, skipped_classes, weekend_party):
    tips = []
    if study_hours < 3:
        tips.append("Try to study at least 3 hours daily to improve your chances.")
    if failed_subjects > 0:
        tips.append("Review your failed subjects and seek help if needed.")
    if skipped_classes > 5:
        tips.append("Avoid skipping classes to keep up with your studies.")
    if weekend_party > 3:
        tips.append("Consider reducing weekend parties for better focus.")
    if not tips:
        tips.append("Keep up the good work!")
    return tips

def predict_pass_and_proba(features_dict):
    features_df = pd.DataFrame([features_dict])
    pred = model.predict(features_df)[0]
    proba = model.predict_proba(features_df)[0][1]
    return pred, proba

if __name__ == "__main__":
    print("College Student Performance Predictor\n")

    features = {
        'studytime': get_int_input("Average daily study hours (1 to 7): ", 1, 7),
        'failures': get_int_input("Number of subjects you failed before (0 or more): ", 0),
        'absences': get_int_input("Number of classes skipped this semester (0 or more): ", 0),
        'age': get_int_input("Your age (16 to 30): ", 16, 30),
        'goout': get_int_input("Social life rating (1 - very low to 5 - very high): ", 1, 5),
        'Dalc': get_int_input("Workday alcohol consumption (1 - very low to 5 - very high): ", 1, 5),
        'Walc': get_int_input("Weekend partying frequency (1 - very low to 5 - very high): ", 1, 5)
    }

    pred, proba = predict_pass_and_proba(features)
    status = "Pass" if pred == 1 else "Fail"

    print(f"\nPrediction: You are likely to {status} this semester.")
    print(f"Confidence: {proba*100:.2f}% chance of passing.\n")

    tips = give_tips(features['studytime'], features['failures'], features['absences'], features['Walc'])
    print("Tips to improve your performance:")
    for tip in tips:
        print("- " + tip)
