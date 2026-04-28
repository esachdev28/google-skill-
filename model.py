import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import joblib
import os

class FairModel:
    def __init__(self):
        self.model = None
        self.accuracy = 0
        
    def prepare_data(self, df, remove_gender=False):
        X = df.drop('loan_status', axis=1)
        y = df['loan_status'].map({'Approved': 1, 'Rejected': 0})
        
        if remove_gender and 'gender' in X.columns:
            X = X.drop('gender', axis=1)
            
        categorical_features = ['employment_status']
        if not remove_gender and 'gender' in X.columns:
            categorical_features.append('gender')
            
        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
            ],
            remainder='passthrough'
        )
        
        return X, y, preprocessor
        
    def train(self, df, remove_gender=False):
        X, y, preprocessor = self.prepare_data(df, remove_gender)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(max_iter=1000))
        ])
        
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        self.accuracy = accuracy_score(y_test, y_pred)
        
        self.model = pipeline
        self.features_used = list(X.columns)
        
        return self.accuracy
        
    def predict(self, input_dict):
        if not self.model:
            raise ValueError("Model not trained yet")
            
        # Ensure we only use features the model was trained on
        input_df = pd.DataFrame([input_dict])
        
        # Select only used features
        available_cols = [col for col in self.features_used if col in input_df.columns]
        input_df = input_df[available_cols]
        
        pred = self.model.predict(input_df)[0]
        prob = self.model.predict_proba(input_df)[0][1]
        
        return {
            'prediction': 'Approved' if pred == 1 else 'Rejected',
            'probability': prob
        }
