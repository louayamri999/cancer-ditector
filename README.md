# SkinAI — Flask Skin Cancer Detection App

## Project Structure

```
your-project/
│
├── model/
│   └── vgg16_malignant_vs_benign.h5   ← your trained model (place it here)
│
└── app/
    ├── app.py
    ├── requirements.txt
    ├── static/style.css
    └── templates/
        ├── base.html
        ├── login.html
        ├── dashboard.html
        ├── predict.html
        ├── result.html
        └── patients.html
```

## Setup & Run

```bash
pip install -r app/requirements.txt

# Place vgg16_malignant_vs_benign.h5 into the model/ folder

cd app
python app.py
```

Open http://127.0.0.1:5000

## Default Login

| Username | Password  |
|----------|-----------|
| admin    | admin123  |

## Model Details

- **Architecture:** VGG16 (fine-tuned, last 20 layers unfrozen)
- **Task:** Binary — Benign (0) vs Malignant (1)
- **Output:** Single sigmoid neuron
- **Preprocessing:** rescale=1/255 (no VGG16 preprocess_input)
- **Input size:** 224 × 224 × 3


## Features

- 🔐 Login / session auth
- 📊 Dashboard with total / malignant / benign counts + recent analyses
- 🔬 Drag-and-drop image upload + VGG16 prediction
- 🗂️ Patient records with search, sort, and delete
- ⚠️  Risk badge: red for Malignant, green for Benign
