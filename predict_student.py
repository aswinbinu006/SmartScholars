#!/usr/bin/env python3
"""
Quick Student Performance Prediction Script
Usage: python predict_student.py
"""

from smartscholars_improved import SmartScholarsPredictor
import json

def get_student_input():
    """Get student data from user input"""
    print("\n=== Student Performance Predictor ===")
    print("Enter student information:")
    
    try:
        student_data = {
            'CA_Performance': float(input('CA Performance (50-100): ')),
            'Previous_GPA': float(input('Previous GPA (5.0-10.0): ')),
            'Attendance': float(input('Attendance % (60-100): ')),
            'Performance_Trend': int(input('Performance Trend (0=declining, 1=improving): ')),
            'Marks_Consistency': float(input('Marks Consistency (0.8-1.0): ')),
            'Poor_Courses_Count': int(input('Poor Courses Count (0-4): ')),
            'Study_Hours': float(input('Study Hours per day (2.0-7.5): '))
        }
        return student_data
    except ValueError:
        print("Invalid input. Please enter numeric values.")
        return None

def main():
    # Load or train model
    try:
        predictor = SmartScholarsPredictor()
        predictor.load_model()
        print("Model loaded successfully!")
    except FileNotFoundError:
        print("No saved model found. Training new model...")
        predictor = SmartScholarsPredictor(n_samples=5000)  # Smaller for quick training
        df = predictor.generate_data()
        X, y = predictor.preprocess_data(df)
        predictor.train_and_evaluate(X, y)
        predictor.save_model()
    
    # Interactive prediction loop
    while True:
        student_data = get_student_input()
        if student_data is None:
            continue
            
        try:
            prediction = predictor.predict_student(student_data)
            
            print(f"\n{'='*50}")
            print("PREDICTION RESULTS:")
            print(f"{'='*50}")
            print(f"Predicted Grade: {prediction['predicted_percentage']}%")
            print(f"Letter Grade: {prediction['predicted_letter']}")
            print(f"Academic Risk: {'YES' if prediction['at_risk'] else 'NO'}")
            print(f"Confidence: {prediction['confidence']:.1%}")
            print(f"{'='*50}")
            
        except Exception as e:
            print(f"Prediction error: {e}")
        
        if input("\nPredict another student? (y/n): ").lower() != 'y':
            break
    
    print("Thank you for using SmartScholars!")

if __name__ == "__main__":
    main()