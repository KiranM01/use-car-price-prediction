from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

# Initialize Flask app
app = Flask(__name__)

# Load the trained model and encoders
try:
    model = joblib.load('model/car_price_model.pkl')
    label_encoders = joblib.load('model/label_encoders.pkl')
    feature_names = joblib.load('model/feature_names.pkl')
    print("✓ Model and encoders loaded successfully")
except FileNotFoundError:
    print("ERROR: Model files not found. Please run train_model.py first.")
    model = None
    label_encoders = None
    feature_names = None

car_companies = [
    'Maruti', 'Hyundai', 'Tata', 'Mahindra', 'Toyota', 'Honda',
    'Skoda', 'Volkswagen', 'Kia', 'Renault', 'Ford', 'BMW', 'Audi'
]

fuel_types = ['Petrol', 'Diesel']
transmissions = ['Manual', 'Automatic']
owners = [1, 2, 3]

car_models = {
    'Maruti': ['Swift', 'Vitara Brezza', 'Alto', 'Wagon R', 'Dzire'],
    'Hyundai': ['I10', 'Creta', 'I20', 'Venue'],
    'Tata': ['Nano', 'Nexon', 'Harrier', 'Tiago'],
    'Mahindra': ['Xuv500', 'Bolero', 'Xuv300'],
    'Toyota': ['Fortuner', 'Innova', 'Corolla'],
    'Honda': ['City', 'Amaze', 'Cr-V'],
    'Skoda': ['Rapid', 'Fabia'],
    'Volkswagen': ['Vento'],
    'Kia': ['Seltos'],
    'Renault': ['Duster', 'Kwid'],
    'Ford': ['Ecosport'],
    'BMW': ['3 Series'],
    'Audi': ['A4', 'Q3', 'Q5']
}

# ========================
# ROUTES
# ========================

@app.route('/')
def home():
    return render_template(
        'index.html',
        companies=car_companies,
        fuel_types=fuel_types,
        transmissions=transmissions,
        owners=owners,
        car_models=car_models
    )


@app.route('/result')
def result():
    return render_template('result.html')


@app.route('/get-models/<company>')
def get_models(company):
    models = car_models.get(company, [])
    return jsonify({'models': models})


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please train the model first.'
            }), 500

        # Get form data
        data = request.get_json()
        
        # Extract and validate input
        company = data.get('company', '').strip()
        model_name = data.get('model', '').strip()
        year = data.get('year', '').strip()
        fuel_type = data.get('fuel_type', '').strip()
        kms_driven = data.get('kms_driven', '').strip()
        transmission = data.get('transmission', '').strip()
        owner = data.get('owner', '').strip()

        # ========================
        # INPUT VALIDATION
        # ========================

        if not all([company, model_name, year, fuel_type, kms_driven, transmission, owner]):
            return jsonify({
                'success': False,
                'error': 'All fields are required!'
            }), 400

        # Validate inputs
        if company not in car_companies:
            return jsonify({
                'success': False,
                'error': f'Invalid company: {company}'
            }), 400

        # Validate year
        try:
            year = int(year)
            if year < 2000 or year > 2025:
                return jsonify({
                    'success': False,
                    'error': 'Year must be between 2000 and 2025'
                }), 400
        except ValueError:
            return jsonify({
                'success': False,
                'error': 'Year must be a valid number'
            }), 400

        # Validate fuel type
        if fuel_type not in fuel_types:
            return jsonify({
                'success': False,
                'error': f'Invalid fuel type: {fuel_type}'
            }), 400

        # Validate KMs driven
        try:
            kms_driven = int(kms_driven)
            if kms_driven < 0:
                return jsonify({
                    'success': False,
                    'error': 'KMs driven cannot be negative'
                }), 400
        except ValueError:
            return jsonify({
                'success': False,
                'error': 'KMs driven must be a valid number'
            }), 400

        # Validate transmission
        if transmission not in transmissions:
            return jsonify({
                'success': False,
                'error': f'Invalid transmission: {transmission}'
            }), 400

        # Validate owner
        try:
            owner = int(owner)
            if owner not in owners:
                return jsonify({
                    'success': False,
                    'error': f'Invalid owner count: {owner}'
                }), 400
        except ValueError:
            return jsonify({
                'success': False,
                'error': 'Owner must be a valid number'
            }), 400

        # ========================
        # FEATURE ENCODING
        # ========================

        features = []
        try:
            # Encode categorical features
            features.append(label_encoders['company'].transform([company])[0])
        except ValueError:
            return jsonify({'success': False, 'error': f'Unknown company: {company}'}), 400
        
        try:
            features.append(label_encoders['model'].transform([model_name])[0])
        except ValueError:
            return jsonify({'success': False, 'error': f'Unknown model: {model_name}'}), 400
        
        features.append(year)
        
        try:
            features.append(label_encoders['fuel_type'].transform([fuel_type])[0])
        except ValueError:
            return jsonify({'success': False, 'error': f'Unknown fuel type: {fuel_type}'}), 400
        
        features.append(kms_driven)
        
        try:
            features.append(label_encoders['transmission'].transform([transmission])[0])
        except ValueError:
            return jsonify({'success': False, 'error': f'Unknown transmission: {transmission}'}), 400
        
        features.append(owner)

        features = np.array(features).reshape(1, -1)
        predicted_price = model.predict(features)[0]

        # Round to nearest thousand
        predicted_price = round(predicted_price, -3)

        return jsonify({
            'success': True,
            'predicted_price': int(predicted_price),
            'formatted_price': f"₹ {int(predicted_price):,}",
            'input_summary': {
                'company': company,
                'model': model_name,
                'year': year,
                'fuel_type': fuel_type,
                'kms_driven': f"{kms_driven:,}",
                'transmission': transmission,
                'owner': f"{owner} Owner(s)"
            }
        })

    except Exception as e:
        print(f"Error: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Error: {str(e)}'
        }), 500


@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Page not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    # Run Flask app in debug mode
    app.run(debug=True, host='0.0.0.0', port=5000)
