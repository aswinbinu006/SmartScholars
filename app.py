from flask import Flask, render_template, request, jsonify
from smartscholars_improved import SmartScholarsPredictor
import os

app = Flask(__name__)

# Initialize predictor globally
predictor = None

def initialize_model():
    """Initialize or load the model"""
    global predictor
    try:
        predictor = SmartScholarsPredictor()
        if os.path.exists('smartscholars_model.pkl'):
            predictor.load_model()
            print("Model loaded successfully!")
        else:
            print("Training new model...")
            df = predictor.generate_data()
            X, y = predictor.preprocess_data(df)
            predictor.train_and_evaluate(X, y)
            predictor.save_model()
            print("Model trained and saved!")
    except Exception as e:
        print(f"Error initializing model: {e}")

@app.route('/')
def index():
    """Main page with input form"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    try:
        # Get form data
        student_data = {
            'CA_Performance': float(request.form['ca_performance']),
            'Previous_GPA': float(request.form['previous_gpa']),
            'Attendance': float(request.form['attendance']),
            'Performance_Trend': int(request.form['performance_trend']),
            'Marks_Consistency': float(request.form['marks_consistency']),
            'Poor_Courses_Count': int(request.form['poor_courses_count']),
            'Study_Hours': float(request.form['study_hours'])
        }
        
        # Make prediction
        if predictor is None:
            return jsonify({'error': 'Model not initialized'})
        
        prediction = predictor.predict_student(student_data)
        
        # Return results
        return jsonify({
            'success': True,
            'prediction': prediction,
            'input_data': student_data
        })
        
    except ValueError as e:
        return jsonify({'error': f'Invalid input: {str(e)}'})
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'})

@app.route('/about')
def about():
    """About page with model information"""
    return render_template('about.html')

if __name__ == '__main__':
    initialize_model()
    app.run(debug=True, host='0.0.0.0', port=5000)