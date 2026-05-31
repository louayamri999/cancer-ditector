import os
import uuid
import sqlite3
from datetime import datetime
from functools import wraps

from flask import (Flask, render_template, request, redirect,
                   url_for, session, flash, g)
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
import numpy as np
from PIL import Image

# ── Lazy-load the model so the app starts even without TF installed ──────────
model = None

# Binary model: sigmoid output, class_indices = {'Benign': 0, 'Malignant': 1}
# Preprocessing: rescale=1./255  (same as training)
# Decision threshold tuned via F1 on test set — adjust if needed
THRESHOLD = 0.52

def get_model():
    global model
    if model is None:
        from tensorflow.keras.models import load_model
        model_path = os.path.join(os.path.dirname(__file__), '..', 'model',
                                  'vgg16_malignant_vs_benign.h5')
        model = load_model(os.path.abspath(model_path))
    return model

# ── App setup ────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'change-me-in-production')

BASE_DIR   = os.path.dirname(__file__)
DB_PATH    = os.path.join(BASE_DIR, 'skin_app.db')
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')
ALLOWED    = {'png', 'jpg', 'jpeg', 'bmp', 'webp'}
IMG_SIZE   = (224, 224)

os.makedirs(UPLOAD_DIR, exist_ok=True)

# ── Database ─────────────────────────────────────────────────────────────────
def get_db():
    if 'db' not in g:
        g.db = sqlite3.connect(DB_PATH, detect_types=sqlite3.PARSE_DECLTYPES)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(e=None):
    db = g.pop('db', None)
    if db: db.close()

def init_db():
    db = sqlite3.connect(DB_PATH)
    db.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL,
            name        TEXT NOT NULL,
            age         INTEGER NOT NULL,
            result      TEXT NOT NULL,
            probability REAL NOT NULL,
            image_path  TEXT NOT NULL,
            created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)
    # Default admin account
    try:
        db.execute("INSERT INTO users (username, password) VALUES (?, ?)",
                   ('admin', generate_password_hash('admin123')))
    except sqlite3.IntegrityError:
        pass
    db.commit()
    db.close()

# ── Auth helpers ─────────────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in first.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED

# ── Prediction ───────────────────────────────────────────────────────────────
def predict_image(path):
    """Binary VGG16: sigmoid output, rescale=1/255, threshold-based decision."""
    img = Image.open(path).convert('RGB').resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0   # matches rescale=1./255 in training
    arr = np.expand_dims(arr, axis=0)
    prob_malignant = float(get_model().predict(arr, verbose=0)[0][0])
    label = "Malignant" if prob_malignant > THRESHOLD else "Benign"
    # Confidence toward the predicted class
    confidence = prob_malignant if label == "Malignant" else (1.0 - prob_malignant)
    return label, round(confidence * 100, 2)

# ── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return redirect(url_for('dashboard') if 'user_id' in session else url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username'].strip()
        password = request.form['password']
        db   = get_db()
        user = db.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        if user and check_password_hash(user['password'], password):
            session['user_id']  = user['id']
            session['username'] = user['username']
            return redirect(url_for('dashboard'))
        flash('Invalid username or password.', 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    db    = get_db()
    stats = db.execute("""
        SELECT
            COUNT(*) as total,
            SUM(CASE WHEN result = 'Malignant' THEN 1 ELSE 0 END) as malignant,
            SUM(CASE WHEN result = 'Benign'    THEN 1 ELSE 0 END) as benign
        FROM patients WHERE user_id = ?
    """, (session['user_id'],)).fetchone()
    recent = db.execute("""
        SELECT * FROM patients WHERE user_id = ?
        ORDER BY created_at DESC LIMIT 5
    """, (session['user_id'],)).fetchall()
    return render_template('dashboard.html', stats=stats, recent=recent, username=session['username'])

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        age  = request.form.get('age', '').strip()
        file = request.files.get('image')

        if not name or not age:
            flash('Name and age are required.', 'danger')
            return redirect(url_for('predict'))
        if not file or not allowed_file(file.filename):
            flash('Please upload a valid image (PNG, JPG, JPEG, BMP, WEBP).', 'danger')
            return redirect(url_for('predict'))

        # Save image
        ext      = secure_filename(file.filename).rsplit('.', 1)[1].lower()
        filename = f"{uuid.uuid4().hex}.{ext}"
        filepath = os.path.join(UPLOAD_DIR, filename)
        file.save(filepath)

        # Run prediction
        try:
            result, prob = predict_image(filepath)
        except Exception as e:
            flash(f'Prediction error: {e}', 'danger')
            return redirect(url_for('predict'))

        # Save to DB
        db = get_db()
        db.execute("""
            INSERT INTO patients (user_id, name, age, result, probability, image_path)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (session['user_id'], name, int(age), result, prob / 100, f'uploads/{filename}'))
        db.commit()

        return render_template('result.html',
                               patient_name=name, age=age,
                               result=result, prob=prob,
                               img=url_for('uploaded_file', filename=filename))

    return render_template('predict.html')

@app.route('/uploads/<filename>')
@login_required
def uploaded_file(filename):
    from flask import send_from_directory
    return send_from_directory(UPLOAD_DIR, filename)

@app.route('/patients')
@login_required
def patients():
    db       = get_db()
    search   = request.args.get('q', '').strip()
    order    = request.args.get('order', 'desc')
    order_sql = 'DESC' if order == 'desc' else 'ASC'
    if search:
        rows = db.execute(f"""
            SELECT * FROM patients WHERE user_id = ? AND name LIKE ?
            ORDER BY created_at {order_sql}
        """, (session['user_id'], f'%{search}%')).fetchall()
    else:
        rows = db.execute(f"""
            SELECT * FROM patients WHERE user_id = ?
            ORDER BY created_at {order_sql}
        """, (session['user_id'],)).fetchall()
    return render_template('patients.html', patients=rows, search=search, order=order)

@app.route('/patients/<int:patient_id>/delete', methods=['POST'])
@login_required
def delete_patient(patient_id):
    db = get_db()
    row = db.execute('SELECT * FROM patients WHERE id = ? AND user_id = ?',
                     (patient_id, session['user_id'])).fetchone()
    if row:
        # Remove image file
        img_path = os.path.join(BASE_DIR, row['image_path'])
        if os.path.exists(img_path):
            os.remove(img_path)
        db.execute('DELETE FROM patients WHERE id = ?', (patient_id,))
        db.commit()
        flash('Record deleted.', 'success')
    return redirect(url_for('patients'))

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    init_db()
    app.run(debug=True)
