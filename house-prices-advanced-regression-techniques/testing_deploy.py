# testing_deploy.py

# 1. Impor semua library yang dibutuhkan
from flask import Flask, request, jsonify
import joblib
import numpy as np # Tambahkan numpy untuk penanganan array yang lebih baik

# 2. Inisialisasi aplikasi flask
app = Flask(__name__)

# 3. Memuat model yang telah disimpan
# Pastikan nama file dan path sudah benar
try:
    joblib_model = joblib.load('gbr_model.joblib')
    print("Model berhasil dimuat.")
except FileNotFoundError:
    print("Error: File model 'gbr_model.joblib' tidak ditemukan.")
    joblib_model = None

# 4. Definisikan endpoint untuk prediksi
@app.route('/predict', methods=['POST'])
def predict():
    if joblib_model is None:
        return jsonify({'error': 'Model tidak dapat dimuat, periksa log server.'}), 500

    # Mengambil data dari request JSON
    data = request.json['data']
    
    # Konversi data menjadi numpy array untuk prediksi
    # Model scikit-learn biasanya mengharapkan input 2D array
    prediction_input = np.array(data)
    
    # Melakukan prediksi
    prediction = joblib_model.predict(prediction_input)
    
    # Mengembalikan hasil prediksi dalam format JSON
    return jsonify({'prediction': prediction.tolist()})

if __name__ == '__main__':
    # Menjalankan aplikasi dalam mode debug
    app.run(debug=True)