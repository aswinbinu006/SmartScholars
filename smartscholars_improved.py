# -*- coding: utf-8 -*-
"""
SmartScholars - Improved Student Performance Prediction Model
Compact, efficient, and modular implementation
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from typing import Dict, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

class SmartScholarsPredictor:
    """Compact student performance prediction system"""
    
    def __init__(self, n_samples: int = 10000, random_state: int = 42):
        self.n_samples = n_samples
        self.random_state = random_state
        self.models = {}
        self.best_model = None
        self.scaler = StandardScaler()
        self.poly = PolynomialFeatures(degree=2, include_bias=False)
        self.feature_names = [
            'CA_Performance', 'Previous_GPA', 'Attendance', 'Performance_Trend',
            'Marks_Consistency', 'Poor_Courses_Count', 'Study_Hours'
        ]
        
    def generate_data(self) -> pd.DataFrame:
        """Generate synthetic student data efficiently"""
        np.random.seed(self.random_state)
        
        # Generate features
        data = {
            'CA_Performance': np.random.randint(50, 100, self.n_samples),
            'Previous_GPA': np.round(np.random.uniform(5.0, 10.0, self.n_samples), 2),
            'Attendance': np.random.randint(0, 101, self.n_samples),
            'Performance_Trend': np.random.choice([0, 1], self.n_samples),
            'Marks_Consistency': np.random.uniform(0.0, 1.0, self.n_samples),
            'Poor_Courses_Count': np.random.randint(0, 5, self.n_samples),
            'Study_Hours': np.random.uniform(0.0, 10.0, self.n_samples)
        }
        
        # Calculate target using vectorized operations
        next_sem_grade = (
            0.6 * data['CA_Performance'] +
            0.1 * (data['Previous_GPA'] * 10) +
            0.1 * data['Attendance'] +
            0.05 * (data['Marks_Consistency'] * 100) -
            2.2 * data['Poor_Courses_Count'] +
            2.8 * data['Study_Hours'] +
            5 * data['Performance_Trend'] +
            np.random.normal(0, 1.8, self.n_samples)
        )
        
        data['Next_Sem_Grade_Percentage'] = np.clip(next_sem_grade, 0, 100)
        
        # Vectorized letter grade mapping
        conditions = [
            data['Next_Sem_Grade_Percentage'] >= 90,
            data['Next_Sem_Grade_Percentage'] >= 80,
            data['Next_Sem_Grade_Percentage'] >= 70,
            data['Next_Sem_Grade_Percentage'] >= 60
        ]
        choices = ['A', 'B', 'C', 'D']
        data['Next_Sem_Letter_Grade'] = np.select(conditions, choices, default='F')
        
        # Risk flag and confidence
        data['At_Risk_Flag'] = (data['Next_Sem_Grade_Percentage'] < 40).astype(int)
        
        return pd.DataFrame(data)
    
    def preprocess_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Clean and preprocess data efficiently"""
        # Remove rows with any nulls (minimal cleaning for synthetic data)
        df_clean = df.dropna()
        
        X = df_clean[self.feature_names]
        y = df_clean['Next_Sem_Grade_Percentage']
        
        return X.values, y.values
    
    def create_models(self) -> Dict[str, Any]:
        """Create model pipelines with preprocessing"""
        models = {
            'Linear': Pipeline([
                ('scaler', StandardScaler()),
                ('poly', PolynomialFeatures(degree=2, include_bias=False)),
                ('model', LinearRegression())
            ]),
            'RandomForest': Pipeline([
                ('scaler', StandardScaler()),
                ('poly', PolynomialFeatures(degree=2, include_bias=False)),
                ('model', RandomForestRegressor(n_estimators=100, max_depth=10, 
                                              random_state=self.random_state, n_jobs=-1))
            ]),
            'SVR': Pipeline([
                ('scaler', StandardScaler()),
                ('poly', PolynomialFeatures(degree=2, include_bias=False)),
                ('model', SVR(kernel='rbf', C=2.0, epsilon=0.1))
            ]),
            'XGBoost': Pipeline([
                ('scaler', StandardScaler()),
                ('poly', PolynomialFeatures(degree=2, include_bias=False)),
                ('model', xgb.XGBRegressor(objective='reg:squarederror', 
                                         n_estimators=100, max_depth=10,
                                         random_state=self.random_state, n_jobs=-1))
            ])
        }
        return models
    
    def train_and_evaluate(self, X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
        """Train all models and return comparison results"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state
        )
        
        self.models = self.create_models()
        results = []
        
        print("Training and evaluating models...")
        for name, model in self.models.items():
            # Train model
            model.fit(X_train, y_train)
            
            # Predictions
            y_pred = model.predict(X_test)
            
            # Cross-validation score
            cv_score = cross_val_score(model, X_train, y_train, cv=5, 
                                     scoring='r2', n_jobs=-1).mean()
            
            # Metrics
            results.append({
                'Model': name,
                'MAE': mean_absolute_error(y_test, y_pred),
                'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
                'R2': r2_score(y_test, y_pred),
                'CV_R2': cv_score
            })
            
            print(f"{name} completed - R2: {r2_score(y_test, y_pred):.4f}")
        
        results_df = pd.DataFrame(results)
        
        # Select best model based on R2 score
        best_idx = results_df['R2'].idxmax()
        best_model_name = results_df.loc[best_idx, 'Model']
        self.best_model = self.models[best_model_name]
        
        print(f"\nBest model: {best_model_name}")
        return results_df
    
    def plot_results(self, results_df: pd.DataFrame):
        """Create compact visualization of results"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Model Performance Comparison', fontsize=16)
        
        # Metrics comparison
        metrics = ['MAE', 'RMSE', 'R2', 'CV_R2']
        for i, metric in enumerate(metrics):
            ax = axes[i//2, i%2]
            bars = ax.bar(results_df['Model'], results_df[metric], 
                         color=['skyblue', 'lightgreen', 'lightcoral', 'gold'])
            ax.set_title(f'{metric} Comparison')
            ax.set_ylabel(metric)
            ax.tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
    
    def predict_student(self, student_data: Dict[str, float]) -> Dict[str, Any]:
        """Predict performance for a single student"""
        if self.best_model is None:
            raise ValueError("Model not trained yet. Call train_and_evaluate first.")
        
        # Convert to DataFrame and predict
        X_new = pd.DataFrame([student_data])[self.feature_names]
        pred_pct = self.best_model.predict(X_new)[0]
        
        # Letter grade mapping
        if pred_pct >= 90: letter = 'A'
        elif pred_pct >= 80: letter = 'B'
        elif pred_pct >= 70: letter = 'C'
        elif pred_pct >= 60: letter = 'D'
        else: letter = 'F'
        
        return {
            'predicted_percentage': round(pred_pct, 2),
            'predicted_letter': letter,
            'at_risk': int(pred_pct < 40),
            'confidence': 0.9  # Simplified confidence score
        }
    
    def save_model(self, filepath: str = 'smartscholars_model.pkl'):
        """Save the trained model"""
        if self.best_model is None:
            raise ValueError("No model to save. Train a model first.")
        joblib.dump(self.best_model, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str = 'smartscholars_model.pkl'):
        """Load a trained model"""
        self.best_model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")

def main():
    """Main execution function"""
    # Initialize predictor
    predictor = SmartScholarsPredictor(n_samples=10000)
    
    # Generate and preprocess data
    print("Generating synthetic data...")
    df = predictor.generate_data()
    X, y = predictor.preprocess_data(df)
    
    print(f"Dataset shape: {X.shape}")
    print(f"Features: {predictor.feature_names}")
    
    # Train and evaluate models
    results = predictor.train_and_evaluate(X, y)
    print("\nModel Comparison Results:")
    print(results.round(4))
    
    # Plot results
    predictor.plot_results(results)
    
    # Example prediction
    sample_student = {
        'CA_Performance': 85,
        'Previous_GPA': 8.5,
        'Attendance': 90,
        'Performance_Trend': 1,
        'Marks_Consistency': 0.95,
        'Poor_Courses_Count': 1,
        'Study_Hours': 5.5
    }
    
    prediction = predictor.predict_student(sample_student)
    print(f"\nSample Prediction:")
    print(f"Input: {sample_student}")
    print(f"Output: {prediction}")
    
    # Save model
    predictor.save_model()
    
    return predictor

if __name__ == "__main__":
    predictor = main()