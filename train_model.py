import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

def main():
    # Load data
    data = pd.read_csv('student-mat.csv')

    # Create target: pass if G3 >= 10 else fail
    data['pass'] = data['G3'].apply(lambda x: 1 if x >= 10 else 0)

    # Features to use
    features = ['studytime', 'failures', 'absences', 'age', 'goout', 'Dalc', 'Walc']
    X = data[features]
    y = data['pass']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Predict and evaluate
    y_pred = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))

    # Save model
    joblib.dump(model, 'student_pass_model.joblib')
    print("Model saved as student_pass_model.joblib")

if __name__ == "__main__":
    main()
