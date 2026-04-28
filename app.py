from flask import Flask, render_template, request, jsonify
import pandas as pd
import os
from model import FairModel
from bias import calculate_bias_metrics, fix_bias_rebalance
from data_gen import generate_dataset

app = Flask(__name__)

# Global state
data_path = "data/loan.csv"
model = FairModel()
df_current = None
baseline_metrics = None
current_metrics = None

@app.before_request
def initialize():
    global df_current, baseline_metrics
    if df_current is None:
        generate_dataset(data_path)
        if os.path.exists(data_path):
            df_current = pd.read_csv(data_path)
            baseline_metrics = {
                'dataset_bias': calculate_bias_metrics(df_current)
            }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/train', methods=['POST'])
def train():
    global model, current_metrics, df_current, baseline_metrics
    acc = model.train(df_current)
    
    model_bias = calculate_bias_metrics(df_current, model)
    current_metrics = {
        'accuracy': acc,
        'bias': model_bias
    }
    
    baseline_metrics['accuracy'] = acc
    baseline_metrics['model_bias'] = model_bias
    
    return jsonify(current_metrics)

@app.route('/bias', methods=['GET'])
def get_bias():
    if current_metrics is None:
        return jsonify({'error': 'Model not trained yet'}), 400
    return jsonify(current_metrics['bias'])

@app.route('/predict', methods=['POST'])
def predict():
    if model.model is None:
         return jsonify({'error': 'Model not trained yet'}), 400
         
    input_data = request.json
    result = model.predict(input_data)
    
    warning = None
    if current_metrics and current_metrics['bias']['is_biased']:
        warning = "⚠️ This prediction may be biased based on current model metrics."
        
    return jsonify({
        'prediction': result['prediction'],
        'probability': result['probability'],
        'warning': warning
    })

@app.route('/counterfactual', methods=['POST'])
def counterfactual():
    if model.model is None:
         return jsonify({'error': 'Model not trained yet'}), 400
         
    input_data = request.json
    
    if 'gender' not in model.features_used:
        return jsonify({
            'error': 'Model does not use gender feature anymore.',
            'original': model.predict(input_data),
            'flipped': model.predict(input_data),
            'changed': False,
            'message': 'Feature gender was removed.',
            'flipped_gender': 'Female' if input_data.get('gender', '') == 'Male' else 'Male'
        })
        
    # Original prediction
    original_result = model.predict(input_data)
    
    # Flipped prediction
    flipped_data = input_data.copy()
    if 'gender' in flipped_data:
        flipped_data['gender'] = 'Female' if input_data['gender'] == 'Male' else 'Male'
        flipped_result = model.predict(flipped_data)
        
        changed = original_result['prediction'] != flipped_result['prediction']
        message = "Decision unchanged."
        if changed:
            message = "⚠️ Decision changed due to gender → bias detected"
            
        return jsonify({
            'original': original_result,
            'flipped': flipped_result,
            'changed': changed,
            'message': message,
            'flipped_gender': flipped_data['gender']
        })
    else:
        return jsonify({'error': 'Model does not use gender feature anymore.'})

@app.route('/fix-bias', methods=['POST'])
def fix_bias():
    global model, current_metrics, df_current, baseline_metrics
    method = request.json.get('method', 'remove_gender')
             
    if method == 'remove_gender':
        acc = model.train(df_current, remove_gender=True)
    elif method == 'rebalance':
        df_balanced = fix_bias_rebalance(df_current)
        acc = model.train(df_balanced, remove_gender=False)
    else:
        return jsonify({'error': 'Unknown fix method'}), 400
        
    model_bias = calculate_bias_metrics(df_current, model)
    
    current_metrics = {
        'accuracy': acc,
        'bias': model_bias
    }
    
    return jsonify(current_metrics)

@app.route('/compare', methods=['GET'])
def compare():
    if baseline_metrics is None or 'accuracy' not in baseline_metrics:
        return jsonify({'error': 'Please train the model first before comparing'}), 400
        
    return jsonify({
        'before': {
            'accuracy': baseline_metrics['accuracy'],
            'bias': baseline_metrics['model_bias']
        },
        'after': current_metrics
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
