# Prediksi Konsumsi Energi Pabrik Baja

**Proyek UAS SDPM · Jalur Manufaktur/Tangible**

Seberapa akurat konsumsi listrik pabrik baja bisa diprediksi satu jam sebelumnya? Proyek ini menggunakan riwayat 24 jam terakhir untuk memperkirakan konsumsi listrik dan menguji apakah prediksi tersebut bisa memberi peringatan dini saat beban akan mencapai puncak.

Meter mencatat energi setiap 15 menit. Misalnya, dengan data sampai pukul 08.00, model memprediksi konsumsi pada interval 08.45 sampai 09.00. Satu prediksi mewakili pemakaian energi selama 15 menit.

**Random Forest menghasilkan rata-rata kesalahan absolut 5,86 kWh per interval** pada data uji, sekitar 49% lebih rendah daripada memakai nilai terakhir. Saat beban mencapai puncak, kesalahannya naik menjadi 24,92 kWh.

[Baca notebook](notebooks/uas_sdpm.ipynb) · [Buka di Google Colab](https://colab.research.google.com/github/hanapiesusu/steel-energy-prediction/blob/main/notebooks/uas_sdpm.ipynb) · [Lihat hasil eksperimen](experiments/experiment_log.csv)

## Sumber data

[Steel Industry Energy Consumption](https://doi.org/10.24432/C52G8C) memuat 35.040 catatan dari satu pabrik baja sepanjang 2018. [CSV asli](data/raw/Steel_industry_data.csv) disimpan tanpa perubahan.

V E, S., Shin, C., & Cho, Y. (2021). *Steel Industry Energy Consumption* [Dataset]. UCI Machine Learning Repository. Lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Metode utama

Pada data asli, 365 catatan pukul 00.00 berada setelah pukul 23.45 dengan tanggal yang sama. [Kode pengolahan data](src/preprocessing.py) menambahkan satu hari pada tanggal catatan tersebut agar jarak antarbaris tetap 15 menit.

Data dibagi berdasarkan urutan waktu target. Sebanyak 70% digunakan untuk pelatihan, 15% untuk validasi, dan 15% untuk pengujian. Model hanya menerima pengukuran sensor yang sudah tersedia saat prediksi dibuat. Jam dan hari target diketahui sebelumnya. Parameter standardisasi dan batas beban puncak dihitung dari data latih.

| Metode | Cara kerja |
|---|---|
| Acuan naif | Memakai nilai terakhir, konsumsi pada jam target kemarin, atau konsumsi pada jam target seminggu lalu sebagai prediksi. Ketiganya diuji terpisah. |
| Ridge | Menggabungkan fitur secara linear dan memberi penalti pada koefisien yang terlalu besar. |
| Random Forest | Merata-ratakan prediksi 200 pohon keputusan. Tiap pohon mempelajari pola dari kombinasi fitur, seperti konsumsi terbaru dan jam target. |
| MLP | Mengolah fitur melalui dua lapisan tersembunyi berisi 64 dan 32 neuron dengan aktivasi ReLU untuk mempelajari hubungan nonlinier. |
| LSTM | Membaca 96 interval secara berurutan dan memperbarui memorinya di setiap langkah. Model menggabungkan ringkasan terakhir dengan informasi kalender target. |
| CNN 1D | Menggeser filter sepanjang urutan data untuk mengenali pola lokal, seperti lonjakan konsumsi. Hasilnya diringkas lalu digabungkan dengan kalender target. |

Ridge, Random Forest, dan MLP memakai 18 fitur tabular, termasuk pembacaan sensor terbaru, konsumsi pada beberapa interval sebelumnya, serta rata-rata satu jam dan 24 jam terakhir. LSTM dan CNN 1D menerima urutan pengukuran beserta fitur kalender.

## Ringkasan eksperimen

Tabel ini merangkum [11 eksperimen](experiments/experiment_log.csv). E2 sampai E10 membandingkan *mean absolute error* (MAE) pada data validasi dalam kWh. Semakin kecil MAE, semakin dekat prediksi dengan konsumsi aktual. Hasil jaringan saraf merupakan rata-rata dari tiga pelatihan dengan seed 42, 43, dan 44.

| No. | Yang diuji | Temuan |
|---|---|---|
| E1 | Satu neuron dengan NumPy dan PyTorch | Keduanya menghasilkan MSE awal 0,38 dan bobot yang sama setelah satu langkah pelatihan. |
| E2 | Standardisasi input MLP | Dengan standardisasi z-score, MAE turun dari 8,775 menjadi 7,983. |
| E3 | Fitur riwayat pada Random Forest | Penambahan riwayat ke fitur kalender menurunkan MAE dari 11,823 menjadi 6,436, sekitar 46%. |
| E4 | Ukuran MLP | MAE untuk konfigurasi (32), (64, 32), dan (128, 64) masing-masing 8,760, 7,983, dan 7,929. Menggandakan jumlah neuron pada dua lapisan hanya memperbaiki MAE sebesar 0,054. |
| E5 | Learning rate MLP | Nilai 0,001 memberi MAE terendah (7,983). Pada 0,1 hasilnya 8,767 dan pada 0,00001 hasilnya 12,172 dengan batas 40 epoch. |
| E6 | Adam dan SGD | Pada learning rate 0,001, MAE Adam 7,983 dan SGD 11,761. Ketika learning rate SGD dinaikkan ke 0,1, MAE-nya mendekati Adam (8,028). |
| E7 | Dropout pada MLP | Dropout 0,2 menurunkan MAE dari 7,983 menjadi 7,637, tetapi MAE saat puncak naik dari 33,45 menjadi 34,46. MLP tanpa dropout dipertahankan untuk perbandingan akhir. |
| E8 | LSTM dan CNN 1D | LSTM lebih akurat (6,656 dibanding 7,279), tetapi rata-rata waktu latihnya lebih lama (62,4 dibanding 9,0 detik). |
| E9 | Panjang riwayat LSTM | Memperpendek riwayat dari 24 jam menjadi 4 jam memangkas waktu latih dari 62,4 menjadi 13,0 detik. MAE naik dari 6,656 menjadi 6,793. |
| E10 | Pembagian kronologis dan acak | MAE Random Forest turun dari 6,436 menjadi 6,344 setelah pengacakan. Evaluasi akhir tetap mengikuti urutan waktu agar model diuji pada periode setelah pelatihan. |
| E11 | Ambang alarm | Menurunkan ambang dari 100% menjadi 80% dari persentil ke-90 data latih menaikkan recall dari 37% menjadi 70%. Precision turun dari 58% menjadi 40%. |

## Hasil pada data uji

Random Forest dipilih karena MAE validasinya paling rendah. Evaluasi akhir mencakup 5.256 interval dari 7 November sampai 31 Desember 2018, sekitar 55 hari. MAE saat puncak hanya menghitung interval dengan konsumsi aktual minimal 83,02 kWh, yaitu persentil ke-90 (P90) data latih.

| Model | MAE validasi (kWh) | MAE uji (kWh) | MAE uji saat puncak (kWh) |
|---|---:|---:|---:|
| Random Forest | **6,44** | **5,86** | 24,92 |
| LSTM | 6,66 | 6,59 | **23,38** |
| CNN 1D | 7,28 | 7,18 | 24,58 |
| MLP | 7,98 | 7,51 | 27,17 |
| Naif, nilai terakhir | 12,32 | 11,59 | 36,72 |
| Naif, jam yang sama minggu lalu | 12,87 | 12,83 | 44,82 |
| Ridge | 13,07 | 12,91 | 39,49 |
| Naif, jam yang sama kemarin | 15,24 | 14,43 | 44,74 |

![Konsumsi aktual dan prediksi Random Forest satu jam sebelumnya pada 19 sampai 25 November 2018](outputs/figures/contoh_minggu.png)

Pada 22 November, prediksi mengikuti kenaikan konsumsi tetapi masih jauh di bawah puncak aktual. Pada 24 November pagi, model justru memperkirakan kenaikan yang tidak terjadi.

### Seberapa berguna alarmnya?

Alarm menyala saat prediksi mencapai **66,416 kWh** atau 80% dari P90 data latih. Ambang ini dipilih pada eksperimen E11. Garis putus-putus pada grafik menunjukkan batas puncak aktual, yaitu 83,02 kWh.

- **Recall 83%** berarti 249 dari 299 interval puncak berhasil terdeteksi.
- **Precision 39%** berarti 249 dari 646 interval yang memicu alarm benar-benar mencapai puncak. Sebanyak 397 lainnya merupakan alarm palsu.

Dengan frekuensi alarm palsu tersebut, operator perlu memeriksa kondisi produksi sebelum menunda beban. Beberapa interval alarm bisa terjadi berturut-turut.

[Metrik lengkap](outputs/metrics/perbandingan_model.csv) · [Prediksi per interval](outputs/metrics/prediksi_test.csv) · [Simulasi pergeseran beban](outputs/metrics/simulasi_geser_beban.csv)

## Keterbatasan

- Data hanya berasal dari satu pabrik selama satu tahun. Kinerja pada pabrik lain dan perubahan pola antartahun belum teruji.
- Periode uji hanya sekitar 55 hari di akhir tahun. Proporsi interval puncaknya 5,7%, lebih rendah dari 10,0% pada data latih.
- Random Forest rata-rata memprediksi konsumsi 24,47 kWh terlalu rendah saat puncak. LSTM memiliki MAE puncak lebih kecil pada data uji, tetapi urutannya terbalik pada validasi.
- Dataset tidak mencantumkan jadwal produksi atau catatan gangguan mesin. Penyebab perubahan konsumsi pada hari tertentu belum bisa dipastikan.
- Tarif listrik dan biaya menunda produksi tidak tersedia. Simulasi hanya memperkirakan energi yang bisa digeser. Penghematan biaya dan pengaruhnya pada beban di waktu tujuan belum dihitung.

## Cara menjalankan

### Google Colab

[Buka notebook di Colab](https://colab.research.google.com/github/hanapiesusu/steel-energy-prediction/blob/main/notebooks/uas_sdpm.ipynb) dan jalankan semua sel dari atas. Sel persiapan sudah memuat URL repositori dan akan mengunduh kode serta data jika folder `src` belum tersedia.

### Komputer lokal

Proyek ini dijalankan dengan Python 3.13. Setelah mengunduh repositori, buka terminal di folder utama yang berisi `requirements.txt`. Jalankan perintah berikut di lingkungan Python yang aktif.

```bash
python -m pip install -r requirements.txt
python src/cek.py
python -m jupyter notebook notebooks/uas_sdpm.ipynb
```

Setelah notebook terbuka, jalankan semua sel secara berurutan. Untuk menjalankan seluruh notebook langsung dari terminal, gunakan perintah berikut sebagai pengganti baris terakhir.

```bash
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --inplace notebooks/uas_sdpm.ipynb
```

Pelatihan penuh memerlukan sekitar 6 menit pada CPU laptop yang digunakan untuk proyek ini. Durasi dapat berbeda di perangkat lain. Eksekusi ulang memperbarui grafik, tabel, log eksperimen, dan model. Opsi `--inplace` juga menyimpan hasil eksekusi ke notebook yang sama.

## Isi repositori

| Lokasi | Isi |
|---|---|
| [notebooks/uas_sdpm.ipynb](notebooks/uas_sdpm.ipynb) | Analisis data, pelatihan, eksperimen, dan interpretasi hasil |
| [src/](src/) | Pengolahan data, arsitektur model, pelatihan, metrik, dan pemeriksaan data |
| [data/raw/](data/raw/) | CSV asli dari UCI |
| [experiments/experiment_log.csv](experiments/experiment_log.csv) | Konfigurasi, metrik, seed, dan waktu latih tiap eksperimen |
| [outputs/](outputs/) | Grafik, tabel perbandingan, prediksi, dan simulasi |
| [models/](models/) | Random Forest, bobot jaringan saraf dari seed 42, dan scaler untuk memuat ulang model |

## Kamus data

| Kolom | Satuan | Penggunaan |
|---|---|---|
| `date` | Tanggal dan waktu | Urutan waktu dan fitur kalender |
| `Usage_kWh` | kWh per 15 menit | Target prediksi dan riwayat konsumsi |
| `Lagging_Current_Reactive.Power_kVarh` | kVarh | Fitur sensor |
| `Leading_Current_Reactive_Power_kVarh` | kVarh | Fitur sensor |
| `Lagging_Current_Power_Factor` | % | Fitur sensor |
| `Leading_Current_Power_Factor` | % | Fitur sensor |
| `CO2(tCO2)` | ton | Dikeluarkan karena korelasinya sangat tinggi dengan konsumsi |
| `NSM` | Detik sejak tengah malam | Identifikasi catatan pukul 00.00 untuk koreksi tanggal |
| `WeekStatus`, `Day_of_week` | Kategori | Informasi hari dihitung ulang dari tanggal yang sudah dikoreksi |
| `Load_Type` | Kategori | Analisis kesalahan setelah prediksi |

## Penggunaan AI

Pada tahap awal proyek, saya menggunakan AI sebagai teman diskusi untuk menjajaki beberapa ide dan menyusun kerangka analisis. Saya juga memanfaatkannya untuk memeriksa tata bahasa dan memperjelas kalimat yang sulit dipahami.
