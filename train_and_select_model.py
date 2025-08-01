import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib
import matplotlib.pyplot as plt
import numpy as np

def main():
    # Load dataset
    data = pd.read_csv('student-mat.csv')
    data['pass'] = data['G3'].apply(lambda x: 1 if x >= 10 else 0)

    features = ['studytime', 'failures', 'absences', 'age', 'goout', 'Dalc', 'Walc']
    X = data[features]
    y = data['pass']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100),
        'SVM': SVC(probability=True)
    }

    best_model_name = None
    best_model = None
    best_accuracy = 0

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"{name} Accuracy: {acc:.4f}")
        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model
            best_model_name = name

    print(f"\nBest Model: {best_model_name} with accuracy {best_accuracy:.4f}")

    joblib.dump(best_model, 'best_student_model_college.joblib')
    print("Saved best model as 'best_student_model_college.joblib'")

    if best_model_name == 'Random Forest':
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        plt.figure(figsize=(8,6))
        plt.title("Feature Importances")
        plt.bar(range(len(features)), importances[indices], align='center')
        plt.xticks(range(len(features)), [features[i] for i in indices], rotation=45)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    main()
