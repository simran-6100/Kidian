# import the necessary packages
from flask import Flask, render_template, redirect, url_for, request, session, Response, jsonify, flash
from flask_cors import CORS
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from supportFile import *
import os
import cv2
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from datetime import datetime

app = Flask(__name__)
CORS(app)

app.secret_key = '1234'
app.config["SQLALCHEMY_DATABASE_URI"] = 'sqlite:///database.db'
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["CACHE_TYPE"] = "null"
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# --- Models ---
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(120), nullable=False)
    reports = db.relationship('Report', backref='user', lazy=True)

class Report(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    type = db.Column(db.String(20)) # 'clinical' or 'image'
    prediction = db.Column(db.String(100))
    probability = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    data = db.Column(db.Text) # Store the JSON input as text

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

with app.app_context():
    db.create_all()

# Define feature names for the clinical model
FEATURE_NAMES = ['age', 'bp', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba', 'bgr', 'bu', 'sc', 'pot', 'wc', 'htn', 'dm', 'cad', 'pe', 'ane']

def safe_float(val, default=0.0):
    if val is None or val == '':
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default

# --- Routes ---
@app.route('/', methods=['GET'])
def landing():
    return render_template('home.html')

@app.route('/home', methods=['GET'])
def home():
    return render_template('home.html')

@app.route('/info', methods=['GET'])
def info():
    return render_template('info.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect(url_for('home'))
        flash('Invalid username or password')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if User.query.filter_by(username=username).first():
            flash('Username already exists')
        else:
            new_user = User(username=username, password=generate_password_hash(password))
            db.session.add(new_user)
            db.session.commit()
            return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout', methods=['GET'])
def logout():
    logout_user()
    return redirect(url_for('landing'))

@app.route('/reports', methods=['GET'])
@login_required
def reports():
    user_reports = Report.query.filter_by(user_id=current_user.id).order_by(Report.created_at.desc()).all()
    return render_template('reports.html', reports=user_reports)

@app.route('/input', methods=['GET'])
@login_required
def input_page():
    return render_template('input.html')

@app.route('/image', methods=['GET'])
@login_required
def image_page():
    return render_template('image.html')

# API: Clinical Prediction
@app.route('/api/predict/clinical', methods=['POST'])
@login_required
def predict_clinical():
    try:
        classifier = pickle.load(open('kidney.pkl', 'rb'))
        data = request.get_json()

        if not data:
            return jsonify({"error": "No data provided"}), 400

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

            # Identify Abnormal Markers
            abnormal_markers = []
            if bp > 140: abnormal_markers.append("High Blood Pressure")
            if al > 0: abnormal_markers.append("Proteinuria (Albumin)")
            if su > 0: abnormal_markers.append("Glycosuria (Sugar)")
            if rbc == 1: abnormal_markers.append("Abnormal RBC")
            if pc == 1: abnormal_markers.append("Abnormal Pus Cells")
            if pcc == 1: abnormal_markers.append("Abnormal Packed Cell Volume")
            if ba == 1: abnormal_markers.append("Blood Alanine Present")
            if bgr > 120: abnormal_markers.append("High Blood Glucose")
            if bu > 20: abnormal_markers.append("High Blood Urea")
            if sc > 1.2: abnormal_markers.append("High Serum Creatinine")
            if pot > 5.0 or pot < 3.5: abnormal_markers.append("Potassium Imbalance")
            if wc > 11000: abnormal_markers.append("High White Blood Cell Count")
            if htn == 1: abnormal_markers.append("Hypertension")
            if dm == 1: abnormal_markers.append("Diabetes Mellitus")
            if cad == 1: abnormal_markers.append("Coronary Artery Disease")
            if pe == 1: abnormal_markers.append("Peripheral Edema")
            if ane == 1: abnormal_markers.append("Anemia")

            x_test = [age, bp, al, su, rbc, pc, pcc, ba, bgr, bu, sc, pot, wc, htn, dm, cad, pe, ane]
            pred = classifier.predict([x_test])[0]
            prob = classifier.predict_proba([x_test])[0][1] * 100
            importances = classifier.feature_importances_
            feature_contrib = []
            for i in range(len(FEATURE_NAMES)):
                feature_contrib.append({
                    "name": FEATURE_NAMES[i],
                    "importance": float(importances[i])
                })

            result = "Chronic Kidney Disease Detected" if pred == 1 else "Normal Kidney"

            # Save Report to Database
            report = Report(
                user_id=current_user.id,
                type='clinical',
                prediction=result,
                probability=prob,
                data=str(data)
            )
            db.session.add(report)
            db.session.commit()

            return jsonify({
                "prediction": result,
                "class": int(pred),
                "probability": round(prob, 2),
                "feature_importance": feature_contrib,
                "abnormal_markers": abnormal_markers
            }), 200
        except Exception as e:
            return jsonify({"error": f"Data processing error: {str(e)}"}), 400

    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500

# API: Image Prediction
@app.route('/api/predict/image', methods=['POST'])
@login_required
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

        if not os.path.exists("static/images"):
            os.makedirs("static/images")
        cv2.imwrite(os.path.join("static/images", "test_image.jpg"), cv2.imread(filepath))

        result = predict()

        # Save Report to Database
        report = Report(
            user_id=current_user.id,
            type='image',
            prediction=result,
            probability=None,
            data=f"Image: {filename}"
        )
        db.session.add(report)
        db.session.commit()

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
