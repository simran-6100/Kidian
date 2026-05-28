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

To launch the diagnostic web application:
```bash
python mySite.py
```
Once started, navigate to the URL provided in the terminal (usually `http://127.0.0.1:5000`) to access the interface.

## 📊 Dataset
The project uses a combination of clinical data and image datasets categorized into 'Normal' and 'Abnormal' to train a robust detection system.
