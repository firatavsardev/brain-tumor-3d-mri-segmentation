# Derin Öğrenme Yöntemleriyle 3B Beyin MRG Görüntülerinde Tümör Bölütleme ve Boyut Analizi

**Batman Üniversitesi — Lisansüstü Eğitim Enstitüsü / Elektrik-Elektronik Mühendisliği Ana Bilim Dalı**  
**Ders:** Derin Öğrenme ve Sinir Ağları (Yüksek Lisans Final Projesi)  
**Hazırlayan:** Fırat AVŞAR  
**Ders Sorumlusu / Danışman:** Dr. Öğr. Üyesi Sedat ÖRENÇ

---

## Hızlı Erişim Bağlantıları

- 📄 **Yüksek Lisans Tezi:** [PDF Tez Dosyası](thesis/Derin_Ogrenme_3D_Beyin_Tumoru_MRI_Segmentasyon_ve_Hacimsel_Analiz_Tezi.pdf) | [Word (.DOCX)](thesis/Derin_Ogrenme_3D_Beyin_Tumoru_MRI_Segmentasyon_ve_Hacimsel_Analiz_Tezi.docx)
- 🌐 **Web ve Masaüstü Arayüzleri:** [NeuroVol 3D Web Sunucusu (`web_server.py`)](web_server.py) • [Streamlit Uygulaması (`app.py`)](app.py)
- 🧊 **3B Çıktılar:** [Tarayıcı 3B HTML Portalı (`outputs/interactive_3d/index.html`)](outputs/interactive_3d/index.html) • [STL 3B Yüzey Ağları (`outputs/meshes_stl/`)](outputs/meshes_stl/)
- 📊 **Deneysel Metrikler:** [Test Özeti CSV](outputs/metrics/test_summary_comparison.csv) • [3B Morfometri CSV](outputs/metrics/test_3d_morphometry_gt_vs_pred.csv) • [Wilcoxon Testleri](outputs/metrics/wilcoxon_tests.csv)

---

## Görsel Önizleme

### 1. NeuroVol 3D Web Platformu (2B Kesitler, WebGL 3B Sahne ve Fiziksel Morfometri)
![NeuroVol 3D Web Stüdyosu](outputs/figures/fig10_web_3d_studio.png)

### 2. Marching Cubes 3B Tümör Rekonstrüksiyonu ve Boyut Kartı
![Marching Cubes 3B Rekonstrüksiyon](outputs/figures/fig07_3d_tumor_reconstruction.png)

### 3. Doğal Uzay Test Karşılaştırması ve 3B Hacim Uyumu
![Model Karşılaştırması](outputs/figures/fig04_model_comparison.png)
![3B Hacim Uyumu](outputs/figures/fig05_volumetric_agreement.png)

---

## 1. Proje Hakkında

Bu çalışmada çok parametreli 3B beyin MRG taramalarından (**FLAIR, T1w, T1ce, T2w**) beyin tümörü alt bölgelerini (**ED**: Peritümöral Ödem, **NCR/NET**: Nekrotik/Kontrast Tutmayan Çekirdek, **ET**: Kontrast Tutan Aktif Tümör) otomatik olarak bölütleyen, ardından orijinal fiziksel uzayda (`240×240×155`, `1.0 mm³`) **3B hacim (`cm³`), 3B kutu boyutları (`Lx×Ly×Lz mm`), 3B Feret çapı (`mm`), RANO 2.0 aksiyal çapları, Marching Cubes yüzey alanı (`mm²`) ve küresellik indeksini ($\Psi$)** hesaplayıp etkileşimli 3B görünümler ve STL dosyaları üreten bir uygulama geliştirilmiştir.

### Veri Kümesi ve Ön İşleme
- **Kaynak:** Medical Segmentation Decathlon (`Task01_BrainTumour` / BraTS) veri setinden bütünlüğü doğrulanan **150 gliom hastası**.
- **Hasta Ayrımı (`seed=42`, tabakalı):** **105 eğitim**, **20 doğrulama** ve **25 bağımsız test** ([data/splits.csv](data/splits.csv)).
- **Ön İşleme:** Arka plan kırpma (`CropForeground`), beyin içi `%0.5–%99.5` aykırı değer kırpması, Z-skoru normalizasyonu ve 4 GB VRAM donanımına uygun `128×128×128` 3B örnekleme.

---

## 2. Hangi Model Neden Seçildi?

Deneyler tek bir orta seviye dizüstü GPU üzerinde (**NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM**) yürütülmüş ve ana omurga olarak **Group Normalization (`G=8`) destekli 3B SegResNet** (değerlendirmede `3B Attention U-Net` ile oluşturulan `0.6 / 0.4` olasılık topluluğu) seçilmiştir:

1. **Tam 3B Hacimsel Öğrenme:** 2B kesit modellerinde Z-ekseni boyunca basamaklı yüzey hataları oluşurken, `3×3×3` 3B evrişimler tümör sınırlarını üç boyutta birlikte yakalar.
2. **4 GB VRAM (`batch_size=1`) Koşulunda GroupNorm Kararlılığı:** Donanım belleği nedeniyle fiziksel yığın boyutu `1` kullanılmak zorundadır. *Batch Normalization* bu durumda kararsızlaşırken, **Group Normalization (`G=8`)** yığın boyutundan bağımsız biçimde kararlı gradyan akışı sağlar.
3. **Kalıntı Bağlantılar ve Dama Tahtasız Yukarı Örnekleme:** `(1, 2, 2, 4)` kalıntı blokları küçük kontrast tutan (**ET**) bölgelerde öğrenmeyi destekler; trilineer yukarı örnekleme ise `ConvTranspose3d` kaynaklı dama tahtası bozulmalarını önler.
4. **Swin UNETR / MedSAM ile Kıyaslama:** `Swin UNETR` gibi Transformer ağları 4 GB VRAM’e sığdırılmakta zorlanırken, `MedSAM` ve `SAM-Med3D` tam otomatik akış yerine kullanıcıdan kutu/nokta işaretlemesi ister. `3B SegResNet` ise ek istem gerektirmeden doğrudan çalışır.
5. **Doğrulama ve İstatistiksel Destek:** 3B SegResNet doğrulamada en yüksek ortalama Dice (**0.8060**) ve testte en yüksek medyan Dice (**0.7965**) skorunu almıştır. `0.6×SegResNet + 0.4×Attention U-Net` topluluğu ise Wilcoxon testine göre tekli SegResNet’e kıyasla WT (`p=0.00025`), ET (`p=0.00083`) ve Ortalama Dice’ta (`p=0.0203`) anlamlı artış sağlamıştır.

---

## 3. Ölçülen Sonuçlar

### 3.1. Eğitim ve Doğrulama Özeti (`128×128×128`, FP16 AMP)

| Model | Parametre | Dönem (En İyi) | En İyi Doğr. Ort. Dice | Tepe VRAM | Eğitim Süresi |
|---|---:|---:|---:|---:|---:|
| **3B U-Net (Temel)** | 1.402.595 | 30 (Ep 22) | 0.7998 | 1267.34 MB | 22.4 dk |
| **3B Attention U-Net** | 1.408.254 | 35 (Ep 29) | 0.7953 | 1482.08 MB | 29.5 dk |
| **3B SegResNet (Önerilen)** | 4.702.227 | 50 (Ep 46) | **0.8060** | 2746.28 MB | 57.5 dk |

### 3.2. Bağımsız Test Kümesi (`n=25`) — Orijinal `240×240×155` (1.0 mm³) Uzay

| Model | WT Dice | TC Dice | ET Dice | Ort. Dice | Medyan Dice | Ort. HD95 (mm) | Süre (sn/hasta) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **3B U-Net (Temel)** | 0.8480 ± 0.080 | 0.7161 ± 0.205 | **0.6922 ± 0.234** | **0.7521 ± 0.144** | 0.7808 | 10.66 ± 13.47 | 0.51 |
| **3B Attention U-Net** | 0.8426 ± 0.091 | 0.7159 ± 0.182 | 0.6641 ± 0.252 | 0.7408 ± 0.162 | 0.7848 | 10.56 ± 11.81 | 0.59 |
| **3B SegResNet (Önerilen)** | 0.8515 ± 0.078 | **0.7274 ± 0.196** | 0.6555 ± 0.257 | 0.7448 ± 0.169 | **0.7965** | 9.98 ± 11.57 | 0.96 |
| **Topluluk (`0.6×SegResNet + 0.4×Att. U-Net`)** | **0.8579 ± 0.076** | **0.7274 ± 0.189** | 0.6641 ± 0.253 | 0.7498 ± 0.164 | 0.7909 | **9.80 ± 11.47** | 1.55 |

*(Not: 3B U-Net ile 3B SegResNet [`p=0.6150`] ve Topluluk [`p=0.2752`] arasındaki aritmetik ortalama Dice farkı istatistiksel olarak anlamlı değildir; ET bölgesindeki `BRATS_042` ve `BRATS_176` gibi çok küçük/kontrast tutmayan birkaç örnek ortalamayı etkilemektedir.)*

### 3.3. 3B Fiziksel Hacim ve Klinik Uyum (`ensemble_segresnet_attunet`, `n=25`)

| Tümör Bölgesi | Uzman / Tahmin Ort. (cm³) | MAE (cm³) | RMSE (cm³) | Pearson $r$ | $R^2$ | ICC(2,1) | Bland-Altman Sapma [LoA] |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Tüm Tümör (WT)** | 94.88 / 93.87 | 14.13 | 23.28 | 0.9200 | 0.8429 | **0.9226** | -1.01 [-47.54, +45.52] |
| **Tümör Çekirdeği (TC)** | 31.70 / 31.76 | 7.30 | 10.52 | 0.9109 | 0.8283 | **0.9129** | +0.06 [-20.99, +21.10] |
| **Kontrast Tutan (ET)** | 17.04 / 17.96 | 3.72 | 5.38 | **0.9584** | **0.9155** | **0.9587** | +0.93 [-9.67, +11.53] |

Ek olarak maksimum 3B Feret çapında `MAE = 13.02 mm` ve `r = 0.7077` (`ICC = 0.6644`) ölçülmüştür.

---

## 4. Kurulum ve Çalıştırma

> [!NOTE]
> Depo boyutunu makul tutmak için büyük ham NIfTI verileri (`data/Task01_BrainTumour/`, `data/preprocessed/`) ve sanal ortam (`.venv/`) `.gitignore` ile hariç tutulmuştur. Eğitilmiş final ağırlıkları (`checkpoints/*_best.pt`), değerlendirme metrikleri, test tahminleri (`outputs/predictions/`), 35 STL modeli, 10 bağımsız HTML 3B görüntüleyici ve tez belgeleri doğrudan depo içindedir.

### 1. Ortamı Kurma ve Ham Veri Setini İndirme (İsteğe Bağlı — Yeniden Çalıştırmak İçin)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONUTF8 = "1"
python -u src\download_dataset.py --n-cases 150
```

### 2. Web Platformunu Başlatma (Önerilen)
*Not: Web stüdyosunda 25 test hastasının ham dilimlerini gezmek için adım 1'deki veri setinin indirilmiş olması gerekir; yeni 4B `.nii.gz` yükleyip canlı bölütleme yapmak ise indirme olmadan da doğrudan `checkpoints/segresnet3d_best.pt` ile çalışır.*
```powershell
.\.venv\Scripts\python.exe web_server.py --port 8088
# Ardından tarayıcıda: http://127.0.0.1:8088
```
*(Windows’ta tek tık için [run_web.bat](run_web.bat), Streamlit sürümü için [run_app.bat](run_app.bat) kullanılabilir.)*

### 3. Tüm Eğitim, Test ve Tez Üretim Hattını Tekrar Çalıştırma
```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -u src\preprocess.py
.\.venv\Scripts\python.exe -u src\train.py --model unet3d --epochs 30 --num-workers 0
.\.venv\Scripts\python.exe -u src\train.py --model attention_unet3d --epochs 35 --num-workers 0
.\.venv\Scripts\python.exe -u src\train.py --model segresnet3d --epochs 50 --num-workers 0
.\.venv\Scripts\python.exe -u src\evaluate.py
.\.venv\Scripts\python.exe -u src\visualize_3d.py
.\.venv\Scripts\python.exe -u src\build_thesis.py --body-pages 29
```

---

## 5. Depo Dizin Yapısı

```text
├── README.md
├── requirements.txt
├── .gitignore
├── web_server.py & web/        # NeuroVol 3D Web Arayüzü (Starlette + WebGL) + run_web.bat
├── app.py                      # Streamlit Arayüzü + run_app.bat
├── checkpoints/                # Eğitilmiş en iyi model ağırlıkları (*_best.pt)
├── data/                       # Hasta listesi (dataset_manifest.csv) ve ayrım (splits.csv)
├── src/                        # Veri indirme, ön işleme, modeller, eğitim, 3B ölçüm ve tez üretimi
├── outputs/
│   ├── figures/                # 300 DPI tez grafikleri ve web ekran görüntüleri
│   ├── interactive_3d/         # Sunucusuz açılabilen 10 bağımsız HTML 3B görüntüleyici + index.html
│   ├── meshes_stl/             # 35 adet STL 3B yüzey ağı
│   ├── metrics/                # Tüm CSV ve JSON test/hacim metrikleri
│   └── predictions/            # Test kümesi için 50 doğal uzay .nii.gz tahmini
└── thesis/
    ├── template/               # Batman Üniversitesi 2026 şablonu ve 2024 kılavuzu
    ├── Derin_Ogrenme_3D_Beyin_Tumoru_MRI_Segmentasyon_ve_Hacimsel_Analiz_Tezi.docx
    └── Derin_Ogrenme_3D_Beyin_Tumoru_MRI_Segmentasyon_ve_Hacimsel_Analiz_Tezi.pdf
```
