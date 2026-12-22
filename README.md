# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech — Jaya Jaya Institut

- **Nama:** reinhardprs
- **Email:** -
- **Id Dicoding:** -

## Business Understanding

Jaya Jaya Institut merupakan institusi pendidikan perguruan yang telah berdiri sejak tahun 2000 dan telah mencetak banyak lulusan dengan reputasi baik. Meskipun demikian, institusi masih menghadapi masalah tingginya jumlah mahasiswa yang tidak menyelesaikan pendidikannya (*dropout*). Dari 4.424 mahasiswa pada dataset, sebanyak 1.421 mahasiswa (32,1%) berstatus **Dropout**, 794 (17,9%) berstatus **Enrolled**, dan 2.209 (49,9%) berstatus **Graduate**.

Dropout berdampak pada reputasi institusi, efisiensi biaya operasional, dan jumlah lulusan berkualitas. Oleh karena itu, Jaya Jaya Institut membutuhkan solusi berbasis data untuk mendeteksi sedini mungkin mahasiswa yang berpotensi dropout sehingga dapat diberikan bimbingan khusus, serta dashboard untuk memantau performa mahasiswa secara berkelanjutan.

### Permasalahan Bisnis

1. **Tingginya angka dropout:** 32,1% mahasiswa tidak menyelesaikan pendidikan.
2. **Tidak ada visibilitas faktor risiko:** institusi belum memiliki dashboard yang memudahkan pemantauan faktor-faktor yang berkaitan dengan dropout, seperti status pembayaran UKT, tunggakan, beasiswa, performa akademik semester 1-2, program studi, dan karakteristik demografis.
3. **Belum ada sistem peringatan dini:** belum tersedia sistem yang dapat memprediksi probabilitas dropout seorang mahasiswa berdasarkan data pendaftaran dan performa akademiknya, sehingga intervensi masih bersifat reaktif.

### Cakupan Proyek

- **Data understanding:** eksplorasi kualitas data, distribusi target, korelasi fitur, dan analisis faktor risiko dropout.
- **Data preparation:** mengubah target menjadi klasifikasi biner (*Dropout* vs *Not Dropout*), scaling fitur numerik, dan one-hot encoding fitur kategorikal dalam satu pipeline.
- **Modeling:** membandingkan Logistic Regression, Random Forest, dan Hist Gradient Boosting; memilih model terbaik berdasarkan F1-Score kelas Dropout pada data validasi.
- **Evaluation:** threshold tuning pada data validasi, evaluasi final pada data test (accuracy, precision, recall, F1-Score, ROC-AUC, confusion matrix, ROC curve), serta permutation importance untuk interpretasi fitur.
- **Dashboard:** dashboard bisnis menggunakan Metabase untuk memantau performa mahasiswa dan faktor risiko dropout.
- **Prototype:** aplikasi Streamlit untuk prediksi individu dan prediksi massal berbasis CSV.
- **Rekomendasi:** menyusun action items untuk Jaya Jaya Institut.

### Persiapan

**Sumber data:** Dataset *Students' Performance* (Realinho, Valentim, Vieira Martins, Mónica, Machado, Jorge, and Baptista, Luís, 2021, UCI Machine Learning Repository, https://doi.org/10.24432/C5MC89). Dataset berisi 4.424 baris dan 37 kolom dengan delimiter `;`. Salinan data disertakan pada `data.csv`.

**Setup environment:**

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate

pip install -r requirements.txt
```

Library utama: `streamlit`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`.

**Struktur folder submission:**

```text
submission/
├── model/
│   ├── model.joblib
│   └── model_metadata.json
├── notebook.ipynb
├── app.py
├── data.csv
├── dashboard_data.csv
├── init_db.sql
├── docker-compose.yml
├── Dockerfile
├── metabase.db.mv.db
├── requirements.txt
├── reinhardprs-dicoding-dashboard.png
└── README.md
```

## Business Dashboard

Dashboard dibuat menggunakan **Metabase** dan dapat diakses pada `http://localhost:3001`. Kredensial Metabase:

- **Email:** `root@mail.com`
- **Password:** `root123`

Database instance Metabase disertakan pada file `metabase.db.mv.db`. Data dashboard berada pada tabel `students` di PostgreSQL (`dashboard_data.csv`, `init_db.sql`).

Untuk menjalankan ulang dashboard sesuai kondisi container saat pengerjaan:

```bash
docker compose up -d
```

Jika ingin menjalankan Metabase secara manual dengan database instance yang telah diekspor:

```bash
docker cp metabase.db.mv.db metabase:/metabase.db/metabase.db.mv.db
```

Dashboard berisi KPI dan visualisasi berikut:

- **KPI:** Total Mahasiswa (4.424), Mahasiswa Dropout (1.421), Tingkat Dropout (32,1%), dan Rata-rata Nilai Semester 2 (10,23).
- **Distribusi Status Mahasiswa:** perbandingan jumlah Graduate, Dropout, dan Enrolled.
- **10 Program Studi dengan Tingkat Dropout Tertinggi:** Biofuel Production Technologies (66,7%), Equinculture (55,3%), Informatics Engineering (54,1%), Management Evening (50,7%), dan lainnya.
- **Tingkat Dropout vs Status UKT:** UKT belum lunas 86,6% vs lunas 24,7%.
- **Tingkat Dropout vs Tunggakan:** memiliki tunggakan 62,0% vs tidak 28,3%.
- **Tingkat Dropout vs Penerima Beasiswa:** non-penerima 38,7% vs penerima 12,2%.
- **Tingkat Dropout berdasarkan Kelompok Umur:** 17-20 tahun 21,2%; 21-24 tahun 33,7%; 25-29 tahun 57,6%; 30+ tahun 54,1%.
- **Tingkat Dropout berdasarkan Jenis Kelamin:** laki-laki 45,1% vs perempuan 25,1%.
- **Rata-rata Mata Kuliah Lulus per Semester** dan **Rata-rata Nilai per Semester** berdasarkan status mahasiswa.
- **Rata-rata Approval Rate per Status:** Graduate 90,2%, Enrolled 66,9%, Dropout 33,9%.

Screenshot dashboard tersedia pada `reinhardprs-dicoding-dashboard.png`.

## Menjalankan Sistem Machine Learning

Prototype sistem machine learning dibuat dengan Streamlit dan memuat model `model/model.joblib` beserta metadata `model/model_metadata.json`.

**Menjalankan secara lokal:**

```bash
pip install -r requirements.txt
streamlit run app.py
```

Setelah dijalankan, buka `http://localhost:8501` pada browser.

Alternatif menjalankan dengan Docker:

```bash
docker build -t jaya-student-app .
docker run -p 8501:8501 jaya-student-app
```

**Fitur prototype:**

- **Prediksi Individu:** form input 36 fitur mahasiswa (data pendaftaran, finansial, performa semester 1 dan 2, indikator ekonomi) dengan preset profil risiko tinggi/rendah/default. Output berupa probabilitas dropout, status prediksi (`Berpotensi Dropout` / `Tidak Berpotensi Dropout`), threshold keputusan, faktor risiko yang terdeteksi, dan rekomendasi tindak lanjut.
- **Prediksi Massal (CSV):** unggah CSV dengan kolom yang sama seperti dataset (tanpa `Status`) untuk memprediksi banyak mahasiswa sekaligus dan mengunduh hasilnya.
- **Insight & Performa Model:** menampilkan metrik model, pola data historis, dan temuan utama.

**Link prototype lokal:** `http://localhost:8501`

**Repositori GitHub:** `https://github.com/reinhardprs/jaya-jaya-institut-dropout`

**Panduan deploy ke Streamlit Community Cloud:**

1. Buka `https://share.streamlit.io` dan login menggunakan akun GitHub.
2. Klik **Create app** lalu pilih **Deploy a public app from GitHub**.
3. Isi Repository: `reinhardprs/jaya-jaya-institut-dropout`, Branch: `main`, Main file path: `app.py`.
4. Klik **Deploy**. Streamlit akan memasang dependencies dari `requirements.txt`.
5. Salin URL publik yang dihasilkan (format `https://<nama-app>.streamlit.app`) dan cantumkan pada bagian ini.

**Link prototype (Streamlit Community Cloud):** https://reinhardprs-jaya-jaya-institut-dropout-app-tykznx.streamlit.app/

## Conclusion

1. **Masalah utama:** Jaya Jaya Institut menghadapi tingkat dropout yang tinggi, yaitu 32,1% dari seluruh mahasiswa. Faktor yang paling berkaitan dengan dropout adalah kondisi finansial (UKT belum lunas dan tunggakan), rendahnya performa akademik semester 1 dan 2 (jumlah mata kuliah lulus dan rata-rata nilai), usia saat pendaftaran yang lebih dewasa, program studi tertentu, serta jenis kelamin.
2. **Solusi machine learning:** Model klasifikasi biner (*Dropout* vs *Not Dropout*) dibangun dengan pipeline `StandardScaler` + `OneHotEncoder` dan dibandingkan antara Logistic Regression, Random Forest, serta Hist Gradient Boosting. **Hist Gradient Boosting** terpilih sebagai model terbaik berdasarkan F1-Score validasi, dengan threshold optimal 0,677 yang dituning pada data validasi.
3. **Hasil evaluasi pada data test:** Accuracy 88,36%, Precision 87,55%, Recall 74,30%, F1-Score 80,38%, dan ROC-AUC 93,17%. Model mampu menjadi alat skrining awal untuk memprioritaskan mahasiswa yang membutuhkan bimbingan, dengan catatan masih ada 25,7% dropout yang terlewat pada threshold tersebut sehingga monitoring berkala tetap diperlukan.
4. **Faktor paling berpengaruh (permutation importance):** jumlah mata kuliah lulus semester 2, status pembayaran UKT, jumlah mata kuliah lulus semester 1, usia saat mendaftar, program studi, tunggakan, dan kepemilikan beasiswa.
5. **Dashboard dan prototype:** Dashboard Metabase merangkum performa mahasiswa dan faktor risiko dropout secara visual. Prototype Streamlit memungkinkan pihak institusi memperoleh estimasi probabilitas dropout seorang mahasiswa secara cepat dan interpretatif.

**Keterbatasan:** Model bersifat prediktif dan berbasis korelasi, bukan kausalitas. Prediksi digunakan sebagai alat bantu prioritas bimbingan, bukan satu-satunya dasar keputusan terhadap mahasiswa. Data berasal dari satu institusi pada periode tertentu sehingga model perlu dievaluasi dan dilatih ulang ketika data baru tersedia.

### Rekomendasi Action Items

- **Program bimbingan khusus berbasis risiko:** gunakan output prototype (probabilitas dropout >= threshold) untuk menyusun daftar prioritas mahasiswa dan menugaskan *academic advisor* melakukan intervensi pada awal semester.
- **Peringatan dini finansial dan skema pembayaran fleksibel:** integrasikan data status UKT dan tunggakan ke sistem monitoring; tawarkan cicilan, penundaan pembayaran, atau konsultasi finansial kepada mahasiswa dengan UKT belum lunas (tingkat dropout 86,6%).
- **Perluas akses beasiswa dan bantuan finansial:** prioritaskan sosialisasi dan penyaluran beasiswa kepada mahasiswa berisiko tinggi, karena penerima beasiswa memiliki tingkat dropout jauh lebih rendah (12,2% vs 38,7%).
- **Sistem early warning akademik semester 1:** pantau jumlah mata kuliah lulus, nilai rata-rata, dan evaluasi mahasiswa sejak semester 1; sediakan kelas remedial, tutor sebaya, atau konseling akademik bagi mahasiswa dengan capaian rendah.
- **Perhatian pada program studi dan kelompok berisiko tinggi:** evaluasi kurikulum, beban studi, dan dukungan pembelajaran pada program studi dengan dropout tertinggi (Biofuel Production Technologies, Equinculture, Informatics Engineering, Management Evening), serta sediakan dukungan khusus bagi mahasiswa usia >=25 tahun yang memiliki risiko dropout lebih tinggi.
- **Integrasi dan evaluasi berkala model:** sematkan prototype ke sistem informasi akademik/internal kampus, lakukan retraining model setiap semester dengan data terbaru, dan pantau metrik recall/F1 serta dampak intervensi terhadap penurunan dropout.
- **Dukungan mentoring adaptif:** mengingat mahasiswa laki-laki memiliki tingkat dropout lebih tinggi (45,1% vs 25,1% pada perempuan), pertimbangkan program mentoring dan keterlibatan komunitas kampus yang inklusif tanpa membedakan perlakuan secara diskriminatif.
