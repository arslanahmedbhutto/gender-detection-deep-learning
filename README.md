# Gender Detection — Deep Learning (Streamlit App)

A binary face classifier that predicts **Male** or **Female** from an image using a custom-trained deep neural network. Built with TensorFlow/Keras and deployed as an interactive Streamlit web app with both **image upload** and **live webcam** support.

---

## Output Screenshot

![App Output](screenshots/output.png)

> *Prediction: Male — 97.45% confidence*

---

## Model Architecture

```
Input (16,384,)        ← 128×128 grayscale image, flattened & L2-normalized
    ↓
Dense(128, ReLU)
    ↓
Dense(64,  ReLU)
    ↓
Dense(2,   Softmax)    ← [Female, Male]
```

| Parameter | Value |
|---|---|
| Total parameters | ~2.1 M |
| Input size | 128 × 128 grayscale |
| Preprocessing | Flatten → L2-normalize (sklearn) |
| Optimizer | Adam (lr = 0.001) |
| Loss | Categorical crossentropy |
| Epochs | 30 |

---

## Dataset

| Split | Images |
|---|---|
| Train | 1,599 (800 Men / 799 Women) |
| Validation | 340 (170 each) |
| Test | 340 (170 each) |

Labels: `women = 0`, `men = 1`

---

## Results

| Metric | Value |
|---|---|
| Train accuracy | ~99.8 % |
| Test accuracy | **85.9 %** |
| Test loss | 0.621 |

---

## Project Structure

```
gender_custom_deep/
├── app.py                      # Streamlit web app
├── gender.keras                # Trained model weights
├── deep_learning_gender.ipynb  # Training notebook (Google Colab)
├── requirements.txt
└── screenshots/
    └── output.png              # App prediction screenshot
```

---

## Installation & Run

```bash
# 1. Clone the repo
git clone https://github.com/Arslan3324/gender-detection-deep-learning.git
cd gender-detection-deep-learning

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## Features

- **Upload Image tab** — drag & drop or browse JPG / JPEG / PNG
- **Live Webcam tab** — click *Take Photo* for an instant prediction
- Displays predicted gender, confidence score, and class probability bars

---

## Requirements

```
streamlit
tensorflow
opencv-python-headless
numpy
pillow
scikit-learn
```

---

## Author

**Arslan Ahmed Bhutto**  
GitHub: [@Arslan3324](https://github.com/Arslan3324)
