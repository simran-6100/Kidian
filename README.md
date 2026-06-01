# Chronic Kidney Disease Detection

This project implements a machine learning system for the early detection of Chronic Kidney Disease (CKD) using both tabular clinical data and medical imaging.

## 🚀 Features
- **Disease Prediction**: Utilizes clinical biomarkers to predict the presence of kidney disease.
- **Image Analysis**: Analyzes kidney-related medical images to distinguish between normal and abnormal cases.
- **Web Interface**: A user-friendly web application built with Python to provide diagnostic predictions.

## 📁 Project Structure
- `mySite.py`: The main entry point for the web application.
- `ckd_Training.py`: Script used for training the ML models.
- `keras_model.h5`: Pre-trained Keras model for image classification.
- `kidney.pkl`: Serialized model for tabular data prediction.
- `kidney_disease.csv`: Dataset containing clinical parameters for CKD.
- `mydata/`: Directory containing training and testing image sets (Normal vs Abnormal).
- `templates/` & `static/`: HTML templates and static assets for the web UI.
- `requirements.txt`: List of necessary Python libraries.

## 🛠️ Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/simran-6100/Kidian.git
   cd Kidian
   ```

2. **Set up a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 💻 Usage

### Running the Application
The models are **pre-trained and provided** in the repository (`keras_model.h5` and `kidney.pkl`), so you **do not need to train them** before running the application.

To launch the diagnostic web application:
```bash
python mySite.py
```
Once started, navigate to the URL provided in the terminal (usually `http://127.0.0.1:5001`) to access the interface.

### Retraining the Model
If you wish to update the models with new data or change hyperparameters, you can run the training script:
```bash
python ckd_Training.py
```
This will regenerate the `.h5` and `.pkl` model files.

## 🚢 Deployment

Since this project is a **Flask application** with a Python backend, it cannot be deployed on static hosting services like GitHub Pages. You will need a platform that supports a Python runtime.

### Recommended Platforms:
- **Render** (Free tier available, easy deployment from GitHub)
- **Railway** (Excellent developer experience, pay-as-you-go)
- **PythonAnywhere** (Dedicated Python hosting, very stable for Flask/Django)
- **Heroku** (Industry standard, though mostly paid now)

### Build Process:
To create a "build" for these platforms, you typically only need to ensure:
1. `requirements.txt` is up-to-date.
2. A `Procfile` is added (for Heroku/Render) specifying the start command:
   `web: gunicorn mySite:app`
3. The model files (`.h5`, `.pkl`) are committed to the repository.

## 📊 Dataset
The project uses a combination of clinical data and image datasets categorized into 'Normal' and 'Abnormal' to train a robust detection system.
