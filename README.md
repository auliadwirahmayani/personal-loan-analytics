# Personal Loan Analytics

Dashboard analisis dan prediksi penerimaan penawaran Personal Loan menggunakan Logistic Regression, K-Nearest Neighbors (KNN), dan Random Forest.

## Fitur dashboard

- Profil Data
- Kinerja Model
- Analisis Fitur
- Simulasi Nasabah
- Prediksi Massal melalui unggahan CSV

## Deploy ke Render

1. Buat repository GitHub baru dan unggah seluruh file dalam folder ini ke root repository.
2. Di Render, pilih **New > Web Service** lalu hubungkan repository GitHub tersebut.
3. Pilih **Runtime: Python**.
4. Build Command: `pip install -r requirements.txt`
5. Start Command: `python app.py`
6. Pilih instance **Free** untuk uji coba.

Aplikasi menggunakan port dari environment variable `PORT` dan bind ke `0.0.0.0` agar dapat diakses oleh Render.

## Catatan

- Dataset `bank_personal_loan_data.csv` harus berada satu folder dengan `app.py`.
- Model dilatih saat aplikasi mulai dijalankan.
- Target prediksi adalah penerimaan penawaran Personal Loan, bukan persetujuan kredit atau prediksi gagal bayar.
- Skor model bukan probabilitas yang telah dikalibrasi dan bukan keputusan persetujuan kredit bank.
- Free web service Render akan tidur setelah 15 menit tanpa trafik dan membutuhkan waktu sekitar satu menit untuk aktif kembali.
- Pastikan hak penggunaan dan ketentuan sumber dataset mengizinkan distribusi file CSV secara publik sebelum repository dibuat Public.
