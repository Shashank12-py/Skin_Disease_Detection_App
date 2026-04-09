"""
Skin Disease Detection Web Application - Flask Backend
=======================================================
Handles image upload/capture, preprocessing, model inference,
disease-specific advice, and serves the frontend pages.
"""

import os
import uuid
import base64
import numpy as np
from flask import Flask, render_template, request, jsonify, url_for
from werkzeug.utils import secure_filename

# ── TensorFlow / Keras import ───────────────────────────────────────────────
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img

# ── App Configuration ───────────────────────────────────────────────────────
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024  # 64 MB max upload to prevent 413 errors
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

# ── Class Labels ─────────────────────────────────────────────────────────────
# Update this list to match the classes your model was trained on, in order.
CLASS_LABELS = [
    "Acne and Rosacea",
    "Actinic Keratosis and Basal Cell Carcinoma",
    "Atopic Dermatitis",
    "Bullous Disease",
    "Cellulitis Impetigo and Bacterial Infections",
    "Eczema",
    "Exanthems and Drug Eruptions",
    "Hair Loss Alopecia",
    "Herpes HPV and STDs",
    "Light Diseases and Pigmentation",
    "Lupus and Connective Tissue",
    "Melanoma Skin Cancer Nevi and Moles",
    "Nail Fungus and Disease",
    "Poison Ivy and Contact Dermatitis",
    "Psoriasis Lichen Planus",
    "Scabies Lyme and Bites",
    "Seborrheic Keratoses and Benign Tumors",
    "Systemic Disease",
    "Tinea Ringworm and Fungal",
    "Urticaria Hives",
    "Vascular Tumors",
    "Vasculitis",
    "Warts Molluscum and Viral"
]

# ── Disease Suggestions ─────────────────────────────────────────────────────
# Provides basic advice for each detected condition.
DISEASE_SUGGESTIONS = {
    "Acne and Rosacea": {
        "severity": "low",
        "advice": "Acne and Rosacea are very common, treatable skin conditions causing redness and bumps.",
        "tips": ["Use non-comedogenic skincare products.", "Wash face twice daily with a gentle cleanser.", "Consult a dermatologist if over-the-counter treatments fail."]
    },
    "Actinic Keratosis and Basal Cell Carcinoma": {
        "severity": "high",
        "advice": "These are pre-cancerous or cancerous lesions primarily caused by excessive sun damage.",
        "tips": ["Seek a dermatologist immediately for evaluation.", "Use broad-spectrum sunscreen daily.", "Avoid prolonged sun exposure and tanning beds."]
    },
    "Atopic Dermatitis": {
        "severity": "moderate",
        "advice": "Also known as eczema, this causes dry, itchy, and inflamed skin.",
        "tips": ["Moisturize at least twice a day.", "Use mild, soap-free cleansers.", "Avoid known allergens or irritants like harsh fabrics."]
    },
    "Bullous Disease": {
        "severity": "high",
        "advice": "These are autoimmune disorders causing fluid-filled blisters on the skin.",
        "tips": ["Do not pop the blisters.", "Consult a doctor for specialized medication and wound care.", "Keep the area clean to avoid secondary infection."]
    },
    "Cellulitis Impetigo and Bacterial Infections": {
        "severity": "high",
        "advice": "Bacterial skin infections can spread rapidly and require medical attention.",
        "tips": ["Consult a medical professional for antibiotics immediately.", "Do not scratch or squeeze the area.", "Maintain strict personal hygiene."]
    },
    "Eczema": {
        "severity": "moderate",
        "advice": "A common inflammatory skin condition causing itchy, red, and dry patches.",
        "tips": ["Use thick, fragrance-free moisturizers.", "Take lukewarm (not hot) baths.", "Ask a doctor about topical steroid treatments."]
    },
    "Exanthems and Drug Eruptions": {
        "severity": "moderate",
        "advice": "A widespread skin rash typically occurring as a reaction to medication or infection.",
        "tips": ["Stop taking any newly introduced non-essential medications immediately.", "Consult your prescribing doctor.", "Use over-the-counter antihistamines if itching occurs."]
    },
    "Hair Loss Alopecia": {
        "severity": "low",
        "advice": "Hair loss or bald patches can stem from genetics, stress, or autoimmune responses.",
        "tips": ["Consult a dermatologist to determine the underlying cause.", "Avoid tight hairstyles.", "Manage stress levels."]
    },
    "Herpes HPV and STDs": {
        "severity": "high",
        "advice": "These are viral infections that cause localized sores or warts.",
        "tips": ["Consult a healthcare provider for antiviral medication.", "Avoid direct contact with the affected area.", "Practice safe hygiene to prevent transmission."]
    },
    "Light Diseases and Pigmentation": {
        "severity": "low",
        "advice": "Disorders causing patches of skin to become darker (hyperpigmentation) or lighter (vitiligo).",
        "tips": ["Apply high-SPF, broad-spectrum sunscreen daily.", "Consult a dermatologist for specialized treatments or creams."]
    },
    "Lupus and Connective Tissue": {
        "severity": "high",
        "advice": "Autoimmune conditions that can cause distinctive skin rashes, often sensitive to light.",
        "tips": ["Consult a rheumatologist and dermatologist.", "Avoid direct sunlight as it can trigger flare-ups.", "Adhere strictly to prescribed treatments."]
    },
    "Melanoma Skin Cancer Nevi and Moles": {
        "severity": "critical",
        "advice": "Melanoma is the most dangerous form of skin cancer. Immediate evaluation is highly recommended.",
        "tips": ["Consult an oncologist or dermatologist immediately.", "Do not delay—early detection saves lives.", "Monitor other moles using the ABCDE rule."]
    },
    "Nail Fungus and Disease": {
        "severity": "low",
        "advice": "Fungal infections can cause nails to become thick, discolored, and brittle.",
        "tips": ["Keep hands and feet clean and dry.", "Over-the-counter antifungal lacquers may help early stages.", "Consult a podiatrist or dermatologist for persistent cases."]
    },
    "Poison Ivy and Contact Dermatitis": {
        "severity": "moderate",
        "advice": "Allergic reactions causing extreme itching and blistering from contact with plants or chemicals.",
        "tips": ["Wash the area thoroughly with soap and water.", "Use calamine lotion or hydrocortisone cream.", "Do not scratch, as it can cause bacterial infections."]
    },
    "Psoriasis Lichen Planus": {
        "severity": "moderate",
        "advice": "Chronic autoimmune conditions causing red, scaly, and thick inflamed patches.",
        "tips": ["Moisturize daily to reduce scaling.", "Consult a dermatologist for topical therapies or biologics.", "Reduce stress, which is a common trigger."]
    },
    "Scabies Lyme and Bites": {
        "severity": "moderate",
        "advice": "Rashes or itchy bumps caused by microscopic mites, tick bites, or insect bites.",
        "tips": ["If lyme is suspected (bullseye rash), see a doctor immediately for antibiotics.", "Wash all bedding and clothing in hot water.", "Use prescribed anti-parasitic creams for scabies."]
    },
    "Seborrheic Keratoses and Benign Tumors": {
        "severity": "low",
        "advice": "These are completely harmless, non-cancerous skin growths that often appear with age.",
        "tips": ["No treatment is medically necessary.", "If they become irritated by clothing, a dermatologist can easily remove them."]
    },
    "Systemic Disease": {
        "severity": "high",
        "advice": "Skin symptoms that may indicate an underlying internal body disease (e.g., liver disease).",
        "tips": ["Consult a primary care physician for comprehensive bloodwork.", "Do not ignore the skin symptoms."]
    },
    "Tinea Ringworm and Fungal": {
        "severity": "moderate",
        "advice": "Common fungal infections causing ring-shaped, red, and itchy rashes.",
        "tips": ["Apply over-the-counter antifungal creams daily.", "Keep the affected area clean and dry.", "Do not share towels or clothing."]
    },
    "Urticaria Hives": {
        "severity": "low",
        "advice": "Sudden outbreaks of swollen, pale red bumps or plaques (hives) due to an allergic reaction.",
        "tips": ["Take an over-the-counter antihistamine.", "Identify and avoid the allergic trigger.", "If accompanied by swelling of the face or breathing issues, seek emergency care immediately."]
    },
    "Vascular Tumors": {
        "severity": "moderate",
        "advice": "Typically benign collections of blood vessels, often appearing purple or red.",
        "tips": ["Consult a specialist to determine the exact type.", "Most do not require treatment unless they bleed frequently.", "Laser therapy is often highly effective."]
    },
    "Vasculitis": {
        "severity": "high",
        "advice": "Inflammation of the blood vessels, often appearing as purple spots or bruises.",
        "tips": ["Seek medical evaluation immediately.", "Can be linked to autoimmune issues or infections.", "Keep the affected area elevated if on the legs."]
    },
    "Warts Molluscum and Viral": {
        "severity": "low",
        "advice": "Harmless but contagious bumps on the skin caused by common viruses like HPV.",
        "tips": ["Over-the-counter treatments can dissolve most common warts.", "Do not scratch or pick them, as they spread easily.", "Consult a doctor for cryotherapy if persistent."]
    },
    "Healthy": {
        "severity": "low",
        "advice": "Skin looks healthy. No visible signs of concerning skin diseases were detected.",
        "tips": [
            "Continue applying broad-spectrum SPF 30+ sunscreen daily",
            "Maintain a good skincare routine",
            "Perform regular self-examinations to monitor for any new changes",
        ],
    },
    "Normal": {
        "severity": "low",
        "advice": "Skin looks healthy. No visible signs of concerning skin diseases were detected.",
        "tips": [
            "Continue applying broad-spectrum SPF 30+ sunscreen daily",
            "Maintain a good skincare routine",
            "Perform regular self-examinations to monitor for any new changes",
        ],
    },
}

# ── Model Loading ────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "saved_model.h5")
model = None


def get_model():
    """Lazy-load the Keras model so the app still starts even if the file
    is temporarily missing (useful during development)."""
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. "
                "Please place your trained saved_model.h5 inside the 'model/' folder."
            )
        model = load_model(MODEL_PATH)
        print(f"[INFO] Model loaded from {MODEL_PATH}")
    return model


# ── Helpers ──────────────────────────────────────────────────────────────────
def allowed_file(filename: str) -> bool:
    """Check whether the uploaded file has an allowed extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image_path: str) -> np.ndarray:
    """Load an image from disk, resize to 224×224, and normalize pixel values."""
    img = load_img(image_path, target_size=(224, 224))
    img_array = img_to_array(img)          # → (224, 224, 3)  float32
    img_array = img_array / 255.0          # Normalize to [0, 1]
    img_array = np.expand_dims(img_array, axis=0)  # → (1, 224, 224, 3)
    return img_array


def save_base64_image(data_url: str) -> tuple:
    """Decode a base64 data-URL and save it as a .png file in uploads/."""
    # Strip the header  e.g. "data:image/png;base64,..."
    header, encoded = data_url.split(",", 1)
    image_data = base64.b64decode(encoded)
    filename = f"capture_{uuid.uuid4().hex[:8]}.png"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    with open(filepath, "wb") as f:
        f.write(image_data)
    return filepath, filename


def get_suggestion(predicted_class: str, confidence: float) -> dict:
    """Return suggestion data based on the predicted disease and confidence."""
    # If confidence is very low, treat as inconclusive
    if confidence < 40:
        return {
            "severity": "inconclusive",
            "advice": "The analysis could not determine a clear condition with sufficient confidence. "
                      "The image may be unclear or the condition may not match the trained categories.",
            "tips": [
                "Try uploading a clearer, well-lit photo of the affected area",
                "Ensure the skin area fills most of the image frame",
                "Consult a dermatologist for a professional evaluation",
            ],
        }

    # Check if we have specific advice for this disease
    if predicted_class in DISEASE_SUGGESTIONS:
        return DISEASE_SUGGESTIONS[predicted_class]

    # Fallback for unknown classes
    return {
        "severity": "unknown",
        "advice": "A skin condition has been detected. Please consult a dermatologist for proper diagnosis.",
        "tips": [
            "Schedule an appointment with a certified dermatologist",
            "Avoid self-treating or using over-the-counter remedies without consultation",
            "Protect the affected area from direct sun exposure",
        ],
    }


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    """Render the home page."""
    return render_template("index.html")


@app.route("/input")
def input_page():
    """Render the upload / camera input page."""
    return render_template("input.html")


@app.route("/result")
def result_page():
    """Render the result page (populated client-side via sessionStorage)."""
    return render_template("result.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept an image (multipart file OR base64 data-URL),
    run it through the model, and return the prediction
    along with disease-specific suggestions.
    """
    filepath = None
    filename = None

    try:
        # ── 1. Receive the image ────────────────────────────────────────
        if "file" in request.files and request.files["file"].filename:
            file = request.files["file"]
            if not allowed_file(file.filename):
                return jsonify({"error": "Unsupported file type. Please upload a PNG, JPG, or WEBP image."}), 400
            filename = secure_filename(f"{uuid.uuid4().hex[:8]}_{file.filename}")
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

        elif "image_data" in request.form:
            # Base64-encoded image from the camera capture
            filepath, filename = save_base64_image(request.form["image_data"])

        else:
            return jsonify({"error": "No image provided. Please upload or capture an image."}), 400

        # ── 2. Preprocess ───────────────────────────────────────────────
        img_array = preprocess_image(filepath)

        # ── 3. Predict ──────────────────────────────────────────────────
        loaded_model = get_model()
        predictions = loaded_model.predict(img_array, verbose=0)
        predicted_index = int(np.argmax(predictions[0]))
        confidence = float(np.max(predictions[0])) * 100

        # Map index → label
        if predicted_index < len(CLASS_LABELS):
            predicted_class = CLASS_LABELS[predicted_index]
        else:
            predicted_class = f"Class {predicted_index}"

        # ── 4. Get suggestion ───────────────────────────────────────────
        suggestion = get_suggestion(predicted_class, confidence)

        # ── 5. Build response ───────────────────────────────────────────
        # Convert saved image to base64 so we can display it on the result page
        with open(filepath, "rb") as img_file:
            img_b64 = base64.b64encode(img_file.read()).decode("utf-8")

        return jsonify({
            "predicted_class": predicted_class,
            "confidence": round(confidence, 2),
            "image": f"data:image/png;base64,{img_b64}",
            "suggestion": suggestion,
        })

    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 500
    except Exception as e:
        print(f"[ERROR] Prediction failed: {e}")
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500
    finally:
        # Clean up the temporary file
        if filepath and os.path.exists(filepath):
            try:
                os.remove(filepath)
            except OSError:
                pass


# ── Entry Point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    app.run(debug=True, port=5000)
