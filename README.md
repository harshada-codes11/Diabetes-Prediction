# 🩺 Diabetes Prediction using Support Vector Machine (SVM)


---

## 📖 Why This Project?

Diabetes affects over **537 million adults** worldwide and is one of the leading causes of blindness, kidney failure, and cardiovascular disease. The earlier it's detected, the better the outcome.

But early detection is hard — diabetes is often asymptomatic. This project builds a **Machine Learning classifier** that takes 8 standard medical measurements and instantly predicts whether a patient is likely to have diabetes.

The goal isn't to replace a doctor — it's to give doctors a fast, data-driven screening tool. 🏥

---

## 📁 Project Structure

```
Diabetes-Prediction/
│
├── Diabetes_Prediction.ipynb        # Google Colab Notebook (humanized & commented)
├── diabetes.csv                     # PIMA Indian Diabetes Dataset
├── Diabetes_Prediction_Report.docx  # Full Project Report
├── Diabetes_Prediction_Presentation.pptx  # 10-Slide Presentation
└── README.md                        # You are here!
```

---

## 📊 Dataset — PIMA Indian Diabetes

| Property | Detail |
|---|---|
| **Source** | National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK) |
| **Population** | Female patients of Pima Indian heritage, age ≥ 21 |
| **Records** | 768 patients |
| **Features** | 8 medical measurements |
| **Target** | `Outcome` — 0 (Non-Diabetic) or 1 (Diabetic) |
| **Class Split** | 500 Non-Diabetic (65.1%) | 268 Diabetic (34.9%) |
| **Missing Values** | None |

### Feature Reference

| Feature | Description | Non-Diabetic Avg | Diabetic Avg |
|---|---|---|---|
| `Pregnancies` | Number of pregnancies | 3.30 | 4.87 |
| `Glucose` | Plasma glucose (mg/dL) | **109.98** | **141.26** |
| `BloodPressure` | Diastolic BP (mm Hg) | 68.18 | 70.82 |
| `SkinThickness` | Triceps skinfold (mm) | 19.66 | 22.16 |
| `Insulin` | 2-hr serum insulin (mu U/ml) | 68.79 | 100.34 |
| `BMI` | Body Mass Index (kg/m²) | 30.30 | 35.14 |
| `DiabetesPedigreeFunction` | Family history score | 0.43 | 0.55 |
| `Age` | Age in years | 31.19 | 37.07 |
| `Outcome` | 🎯 **TARGET**: 0 = Non-Diabetic, 1 = Diabetic | — | — |

---

## 🔧 Tools & Libraries

| Tool | Purpose |
|---|---|
| Python 3 | Programming language |
| Google Colab | Development environment |
| NumPy, Pandas | Data handling |
| Matplotlib, Seaborn | Visualization |
| Scikit-learn | StandardScaler, SVM, metrics |

---

## 🔄 Workflow

```
Load Data → EDA → Separate X & Y → StandardScaler → Train/Test Split → SVM Training → Evaluate → Predict
```

### Step-by-Step

**1. Import Libraries**
- NumPy, Pandas, Matplotlib, Seaborn
- Scikit-learn: `StandardScaler`, `train_test_split`, `svm`, `accuracy_score`

**2. Load & Explore Data**
- Load `diabetes.csv` → 768 rows × 9 columns
- Check class distribution: 500 Non-Diabetic vs 268 Diabetic
- Group mean comparison — Glucose shows the biggest difference (141 vs 110)

**3. Separate Features & Target**
- `X = diabetes_dataset.drop('Outcome')` → 8 medical features
- `Y = diabetes_dataset['Outcome']` → 0 or 1 labels

**4. Standardize with StandardScaler**
- **Critical for SVM** — algorithm is distance-based; raw scales are hugely different (Insulin 0–846 vs DiabetesPedigreeFunction 0.07–2.42)
- `scaler.fit(X)` → learns mean & std from X
- `scaler.transform(X)` → transforms to mean=0, std=1

**5. Train/Test Split**
- 80% training (614) / 20% testing (154)
- `stratify=Y` → preserves 65/35 class balance in both splits

**6. Train SVM**
- `classifier = svm.SVC(kernel='linear')`
- `classifier.fit(X_train, Y_train)`

**7. Evaluate**
- Training Accuracy: ~78.07%
- Test Accuracy: ~77.27%

**8. Predict for New Patient**
- Reshape input → StandardScale → Predict

---

## 📈 Results

| Metric | Training | Test |
|---|---|---|
| Accuracy | ~78.07% | ~77.27% |
| Accuracy Gap | ~0.80% | ← Very small, no overfitting |
| Naive Baseline | 65.1% | ← Always predict "Non-Diabetic" |
| **Improvement over baseline** | — | **+12.17%** |

> The small gap between training and test accuracy confirms the model generalizes well and is **not overfitting**.

---

## 💡 Key Insights

- **Glucose is the #1 predictor** — the gap between diabetic (141 mg/dL) and non-diabetic (110 mg/dL) groups is the largest of any feature
- **StandardScaler is non-negotiable for SVM** — without it, high-range features like Insulin would dominate distance calculations
- **Stratified splitting** ensures the class imbalance doesn't cause the model to cheat on the evaluation
- **The model beats the naive baseline** (65.1%) by over 12 percentage points
- **False Negatives** (missing a diabetic patient) are the most critical error — future work should optimize for recall

---

## 🚀 How to Run

### Option 1: Google Colab ✅ (Recommended)
1. Open [colab.research.google.com](https://colab.research.google.com)
2. Upload `Diabetes_Prediction.ipynb`
3. Upload `diabetes.csv` to the session (Files icon → Upload)
4. **Runtime → Run all**

### Option 2: Local (Jupyter)
```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/Diabetes-Prediction.git
cd Diabetes-Prediction

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn

# Launch
jupyter notebook Diabetes_Prediction.ipynb
```

---

## 🔮 Predict for a New Patient

```python
import numpy as np

# (Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age)
input_data = (5, 166, 72, 19, 175, 25.8, 0.587, 51)

# Step 1: Convert to numpy array
input_data_as_numpy_array = np.asarray(input_data)

# Step 2: Reshape for single prediction
input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

# Step 3: Standardize using the SAME scaler from training
std_data = scaler.transform(input_data_reshaped)

# Step 4: Predict
prediction = classifier.predict(std_data)

if prediction[0] == 0:
    print("🟢 Non-Diabetic — The person is NOT likely to have diabetes")
else:
    print("🔴 Diabetic — The person IS likely to have diabetes")

# Output for this example: 🔴 Diabetic
```

> ⚠️ **Disclaimer:** This is an ML-based screening tool. Always consult a qualified medical professional for diagnosis.

---

## 🔭 Future Improvements

- [ ] Handle zero-value anomalies in Glucose, Insulin, BMI (zeros are medically impossible — treat as missing)
- [ ] Try `kernel='rbf'` for a non-linear decision boundary
- [ ] Hyperparameter tuning with `GridSearchCV` (C parameter, kernel, gamma)
- [ ] Evaluate using ROC-AUC for better insight on the imbalanced dataset
- [ ] Compare with Logistic Regression, Random Forest, XGBoost
- [ ] Deploy as a Streamlit web app for medical screening

---

## 📚 References

- [PIMA Indian Diabetes Dataset — UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/Pima+Indians+Diabetes+Database)
- [Scikit-learn SVM Documentation](https://scikit-learn.org/stable/modules/svm.html)
- Cortes, C. & Vapnik, V. (1995). *Support-vector networks*. Machine Learning, 20(3), 273–297
- Smith, J.W. et al. (1988). *Using the ADAP Learning Algorithm to Forecast the Onset of Diabetes Mellitus*

---

## 👤 Author

**Harshada Patil**
AI/ML 

---
