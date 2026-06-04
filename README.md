# 🩺 Non-Invasive Blood Pressure Prediction using rPPG

> Predicting blood pressure from fingertip video using remote photoplethysmography (rPPG) and machine learning — no hardware device required.

---

## 📌 Overview

This project explores whether a **smartphone camera alone** can be used to estimate a person's blood pressure — without any physical sensor or medical device.

The approach is based on **rPPG (remote Photoplethysmography)** — a technique that detects subtle changes in skin color caused by blood flow under the skin. When the heart pumps, blood volume in the fingertip changes slightly, and this change is captured as a variation in the red channel intensity of a video frame. This signal, called a **PPG waveform**, carries physiological information directly correlated with cardiovascular health and blood pressure.

---

## 🧠 The Core Idea

```
Smartphone Camera
       ↓
Fingertip Video (.mp4)
       ↓
Frame-by-Frame Processing
  → Gaussian blur (noise removal)
  → Region of Interest (ROI) extraction
  → Red channel intensity extraction
       ↓
Raw PPG Signal
       ↓
Signal Normalization
       ↓
Butterworth Bandpass Filter (0.5 Hz – 4 Hz)
  → Keeps only heartbeat frequency range
  → Removes body movement and camera flicker noise
       ↓
Feature Extraction
  → Systolic & Diastolic peak detection
  → First & Second derivatives
  → Hankel Transform
  → Signal split into temporal segments
       ↓
Machine Learning Model
       ↓
Blood Pressure Prediction (mmHg)
```

---

## 📂 Project Structure

```
ppg-bp-predictor/
│
├── MLA_DPP.ipynb                  ← Core signal processing pipeline
│   ├── Video loading (OpenCV)
│   ├── ROI extraction
│   ├── Red vs Green channel comparison
│   ├── Gaussian blur & normalization
│   ├── Butterworth bandpass filter
│   ├── Peak detection (systolic + diastolic)
│   ├── First & second derivative extraction
│   ├── Hankel transform
│   └── Feature export to Excel
│
├── MLA_project_Pre_process_.ipynb ← Preprocessing on real collected data
│   ├── Google Drive video loading
│   ├── Multi-sample preprocessing pipeline
│   └── Signal visualization & validation
│
├── MLA_model_building_testing.ipynb ← ML model training & evaluation
│   ├── Feature loading (final_dataset.csv)
│   ├── Label loading (output_label.csv)
│   ├── Polynomial Regression model
│   └── R² evaluation
│
├── final_dataset.csv              ← Extracted PPG features (81 samples)
├── output_label.csv               ← Blood pressure labels (mmHg)
└── README.md
```

---

## ⚙️ Technical Pipeline — In Depth

### 1. Video to PPG Signal

Each video frame is processed to extract the average red channel intensity from a defined Region of Interest (ROI) on the fingertip.

```python
# Per frame processing
roi = frame[y:y+h, x:x+w]
frame_blurred = cv2.GaussianBlur(roi, (5, 5), 0)
avg_intensity = np.mean(frame_blurred[:, :, 2])  # Red channel
ppg_values.append(avg_intensity)
```

**Why Red channel?**
Hemoglobin absorbs red light more strongly than green light during the systolic phase. For fingertip measurement, the red channel consistently shows higher signal-to-noise ratio than the green channel — validated experimentally in this project.

---

### 2. Signal Filtering — Butterworth Bandpass

```python
from scipy.signal import butter, filtfilt

def butter_bandpass_filter(data, lowcut=0.5, highcut=4.0, fs=30, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut/nyq, highcut/nyq], btype='band')
    return filtfilt(b, a, data)
```

The filter passes only **0.5 Hz to 4.0 Hz** — corresponding to 30–240 BPM, the full physiological range of human heart rate. Everything outside this range (body movement artifact, camera flicker, slow drift) is removed.

---

### 3. Feature Extraction

After filtering, the following features are extracted per signal:

| Feature | Description |
|---|---|
| Systolic peaks | Primary pulse peaks — related to systolic BP |
| Diastolic peaks | Secondary pulse peaks — related to diastolic BP |
| First derivative | Rate of change of the PPG waveform |
| Second derivative | Acceleration waveform — arterial stiffness indicator |
| Hankel transform | Mathematical transform capturing signal structure |
| Temporal segments | Signal split into 3 equal parts (trimesters) |

Each segment contributes approximately **112 feature values**, giving a total feature vector of **~337 values** per sample.

---

### 4. Dataset

| Property | Value |
|---|---|
| Data collection | Fingertip videos recorded on smartphone |
| Subjects | Real human participants |
| Samples | 81 recordings |
| Feature dimensions | 337 per sample |
| Labels | Blood pressure (mmHg) measured manually |
| Platform | Google Colab + Google Drive |

---

### 5. Model

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)
model = LinearRegression()
model.fit(X_poly_train, y_train)

# R² Score: 0.57
```

Polynomial Regression (degree=2) was used as the baseline model.

**R² Score: 0.57** — indicating the model explains 57% of variance in blood pressure from raw PPG features.

---

## 📊 Results

| Metric | Value |
|---|---|
| Model | Polynomial Regression (degree=2) |
| R² Score | 0.57 |
| Dataset size | 81 samples |
| Feature vector | 337 dimensions |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| **Python 3** | Core language |
| **OpenCV (cv2)** | Video processing, frame extraction, ROI |
| **NumPy** | Array operations, signal processing |
| **SciPy** | Butterworth filter, peak detection, Hankel transform |
| **Matplotlib** | Signal visualization |
| **scikit-learn** | Polynomial features, regression, evaluation |
| **openpyxl** | Feature export to Excel |
| **Google Colab** | Development environment |

---

## 🚀 How to Run

### Prerequisites

```bash
pip install opencv-python numpy scipy matplotlib scikit-learn openpyxl
```

### Steps

**Step 1 — Signal Processing**
Open `MLA_DPP.ipynb` in Google Colab.
Upload your fingertip video files (`.mp4`).
Run all cells — this generates `final_dataset.xlsx`.

**Step 2 — Preprocessing Validation**
Open `MLA_project_Pre_process_.ipynb`.
Mount Google Drive and point to your video folder.
Run cells to validate signal quality across multiple samples.

**Step 3 — Model Training**
Open `MLA_model_building_testing.ipynb`.
Upload `final_dataset.csv` and `output_label.csv`.
Run all cells to train and evaluate the model.

---

## 📱 Data Collection Protocol

To replicate this project with your own data:

1. Place fingertip flat on smartphone rear camera
2. Ensure camera flash/torch is ON for better signal
3. Record for minimum 30 seconds, 30 FPS
4. Keep finger still — minimize movement artifacts
5. Measure actual blood pressure with a standard sphygmomanometer immediately before/after recording
6. Note the BP reading as the label for that video

---

## 🔬 Why This Problem Matters

Hypertension (high blood pressure) affects **1.28 billion adults worldwide** (WHO, 2023) and is a leading cause of heart disease and stroke. Regular monitoring is critical — but traditional cuffs are inconvenient and often unavailable.

A smartphone-based solution could enable:
- Continuous passive monitoring
- Remote patient tracking
- Early detection in resource-limited settings
- Integration into existing health apps

This project is a step toward that goal — demonstrating that meaningful cardiovascular signals can be extracted from standard video hardware.

---

## ⚠️ Limitations & Future Work

**Current limitations:**
- Small dataset (81 samples) — larger datasets needed for clinical validation
- Polynomial regression overfits with high-dimensional features
- No demographic normalization (age, skin tone effects on PPG)
- Single device type tested

**Planned improvements:**
- Expand dataset using benchmark PPG-BP datasets (MIMIC, PPG-BP)
- Replace Polynomial Regression with XGBoost / Random Forest
- Add physiological features: PTT, Augmentation Index, Pulse Rate
- Implement KNN imputation for missing values
- Add BHS standard evaluation (within 5 mmHg, within 10 mmHg)

---

## 📚 References

- Allen, J. (2007). *Photoplethysmography and its application in clinical physiological measurement.* Physiological Measurement, 28(3).
- Luo, H. et al. (2019). *Smartphone-based blood pressure measurement using transdermal optical imaging technology.* Circulation: Cardiovascular Imaging.
- World Health Organization. (2023). *Hypertension Fact Sheet.*

---

## 👤 Author

**Shreshth Tiwari**
B.Tech | Machine Learning & Signal Processing

[![GitHub](https://img.shields.io/badge/GitHub-shreshth2445-black?logo=github)](https://github.com/shreshth2445)

---

> *"The best diagnostic tool is one that's already in everyone's pocket."*
