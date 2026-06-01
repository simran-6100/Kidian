# import the necessary packages
from flask import Flask, render_template, redirect, url_for, request, session, Response, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from supportFile import *
import os
import cv2
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)
CORS(app)

app.secret_key = '1234'
app.config["CACHE_TYPE"] = "null"
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

# Define feature names for the clinical model
FEATURE_NAMES = ['age', 'bp', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba', 'bgr', 'bu', 'sc', 'pot', 'wc', 'htn', 'dm', 'cad', 'pe', 'ane']

@app.route('/', methods=['GET'])
def landing():
    return render_template('home.html')

@app.route('/home', methods=['GET'])
def home():
    return render_template('home.html')

@app.route('/info', methods=['GET'])
def info():
    return render_template('info.html')

@app.route('/input', methods=['GET'])
def input_page():
    return render_template('input.html')

@app.route('/image', methods=['GET'])
def image_page():
    return render_template('image.html')

def safe_float(val, default=0.0):
    if val is None or val == '':
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default

# API: Clinical Prediction
@app.route('/api/predict/clinical', methods=['POST'])
def predict_clinical():
    try:
        classifier = pickle.load(open('kidney.pkl', 'rb'))
        data = request.get_json()

        if not data:
            return jsonify({"error": "No data provided"}), 400

        # Extract features in the specific order the model expects
        # mapping logic for categorical values
        try:
            age = safe_float(data.get('age'), 0)
            bp = safe_float(data.get('bp'), 0)
            al = safe_float(data.get('al'), 0)
            su = safe_float(data.get('su'), 0)
            rbc = 0 if data.get('rbc') == 'normal' else 1
            pc = 0 if data.get('pc') == 'normal' else 1
            pcc = 0 if data.get('pcc') == 'notpresent' else 1
            ba = 0 if data.get('ba') == 'notpresent' else 1
            bgr = safe_float(data.get('bgr'), 0)
            bu = safe_float(data.get('bu'), 0)
            sc = safe_float(data.get('sc'), 0)
            pot = safe_float(data.get('pot'), 0)
            wc = safe_float(data.get('wc'), 0)
            htn = 0 if data.get('htn') == 'no' else 1
            dm = 0 if data.get('dm') == 'no' else 1
            cad = 0 if data.get('cad') == 'no' else 1
            pe = 0 if data.get('pe') == 'no' else 1
            ane = 0 if data.get('ane') == 'no' else 1

            x_test = [age, bp, al, su, rbc, pc, pcc, ba, bgr, bu, sc, pot, wc, htn, dm, cad, pe, ane]

            # 1. Get the class prediction
            pred = classifier.predict([x_test])[0]

            # 2. Get the probability (Risk Score)
            # predict_proba returns [[prob_class_0, prob_class_1]]
            prob = classifier.predict_proba([x_test])[0][1] * 100

            # 3. Get Feature Importance for this specific prediction
            # Since RF is a global model, we use the overall importance scaled by the value
            # A better way would be SHAP, but for a simple artifact, we use model importances
            importances = classifier.feature_importances_
            feature_contrib = []
            for i in range(len(FEATURE_NAMES)):
                feature_contrib.append({
                    "name": FEATURE_NAMES[i],
                    "importance": float(importances[i])
                })

            result = "Chronic Kidney Disease Detected" if pred == 1 else "Normal Kidney"

            return jsonify({
                "prediction": result,
                "class": int(pred),
                "probability": round(prob, 2),
                "feature_importance": feature_contrib
            }), 200
        except Exception as e:
            return jsonify({"error": f"Data processing error: {str(e)}"}), 400

    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500

# API: Image Prediction
@app.route('/api/predict/image', methods=['POST'])
def predict_image():
    try:
        if 'photo' not in request.files:
            return jsonify({"error": "No photo uploaded"}), 400

        photo = request.files['photo']
        if photo.filename == '':
            return jsonify({"error": "No selected file"}), 400

        savepath = 'upload/'
        if not os.path.exists(savepath):
            os.makedirs(savepath)

        filename = secure_filename(photo.filename)
        filepath = os.path.join(savepath, filename)
        photo.save(filepath)

        # Copy to the location the predict() function expects
        if not os.path.exists("static/images"):
            os.makedirs("static/images")
        cv2.imwrite(os.path.join("static/images", "test_image.jpg"), cv2.imread(filepath))

        result = predict()
        return jsonify({
            "prediction": result,
            "image_url": f"/static/images/test_image.jpg"
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.after_request
def add_header(response):
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, post-check=0, pre-check=0, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '-1'
    return response

if __name__ == '__main__' and run:
    app.run(host='0.0.0.0', port=5001, debug=True, threaded=True)
