"""
Titanic Survival Prediction System - Model Building
CSC415 Holiday Assignment - Project 4 (Part A)
Author: SOMADE TOLUWANI (22CH032062)

This script builds a Random Forest Classifier to predict passenger survival
using the Titanic dataset with 5 selected features.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

def build_and_train_model():
    print("=" * 60)
    print("🚢 Titanic Survival Prediction - Model Building")
    print("=" * 60)
    
    # Step 1: Load Dataset (using seaborn's dataset via URL)
    print("\n📊 Loading Titanic Dataset...")
    url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    df = pd.read_csv(url)
    
    # Step 2: Feature Selection (Select 5 features as per assignment)
    # Pclass, Sex, Age, SibSp, Fare
    selected_features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Fare']
    target = 'Survived'
    
    X = df[selected_features].copy()
    y = df[target].copy()
    
    # Step 3: Handling Missing Values
    print("🔧 Handling missing values...")
    X['Age'] = X['Age'].fillna(X['Age'].median())
    X['Fare'] = X['Fare'].fillna(X['Fare'].median())
    
    # Step 4: Encoding Categorical Variables
    print("🔤 Encoding categorical variables...")
    le_sex = LabelEncoder()
    X['Sex'] = le_sex.fit_transform(X['Sex']) # male=1, female=0 usually
    
    # Step 5: Feature Scaling
    print("📏 Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Step 6: Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    # Step 7: Algorithm - Random Forest Classifier
    print("🤖 Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    
    # Step 8: Evaluation
    y_pred = model.predict(X_test)
    print("\n📈 Classification Report:")
    print("-" * 60)
    print(classification_report(y_test, y_pred, target_names=['Did Not Survive', 'Survived']))
    print(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
    
    # Step 9: Save Model
    print("\n💾 Saving model to disk...")
    model_data = {
        'model': model,
        'scaler': scaler,
        'le_sex': le_sex,
        'features': selected_features
    }
    joblib.dump(model_data, 'titanic_survival_model.pkl')
    print("   ✅ Saved as 'titanic_survival_model.pkl'")
    
    print("\n" + "=" * 60)
    print("✅ Model Building Complete!")

if __name__ == '__main__':
    build_and_train_model()
