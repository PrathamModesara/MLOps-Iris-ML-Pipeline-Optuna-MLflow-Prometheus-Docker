from flask import Flask, request, jsonify
import joblib
import time

from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST
)


# =========================================================
# 1. CREATE FLASK APPLICATION
# =========================================================

app = Flask(__name__)


# =========================================================
# 2. LOAD TRAINED MACHINE LEARNING MODEL
# =========================================================

MODEL_PATH = "models/iris_model.pkl"

model = joblib.load(MODEL_PATH)


# =========================================================
# 3. IRIS CLASS NAMES
# =========================================================

class_names = [
    "setosa",
    "versicolor",
    "virginica"
]


# =========================================================
# 4. PROMETHEUS METRICS
# =========================================================

# Total number of prediction requests
PREDICTION_REQUESTS = Counter(
    "prediction_requests_total",
    "Total number of prediction requests"
)


# Total number of successful predictions
PREDICTIONS = Counter(
    "predictions_total",
    "Total number of successful predictions"
)


# Prediction request latency
PREDICTION_LATENCY = Histogram(
    "prediction_request_latency_seconds",
    "Time taken to process prediction requests"
)


# =========================================================
# 5. HOME ENDPOINT
# =========================================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "message": "Iris ML Model API is running",
        "status": "success",
        "endpoints": [
            "/",
            "/health",
            "/predict",
            "/metrics"
        ]
    })


# =========================================================
# 6. HEALTH CHECK ENDPOINT
# =========================================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy",
        "model": "RandomForest",
        "model_loaded": True
    })


# =========================================================
# 7. PREDICTION ENDPOINT
# =========================================================

@app.route("/predict", methods=["POST"])
def predict():

    # -----------------------------------------------------
    # Start timer
    # -----------------------------------------------------

    start_time = time.time()

    # -----------------------------------------------------
    # Count incoming prediction request
    # -----------------------------------------------------

    PREDICTION_REQUESTS.inc()

    try:

        # -------------------------------------------------
        # Get JSON request
        # -------------------------------------------------

        data = request.get_json()

        # -------------------------------------------------
        # Check features
        # -------------------------------------------------

        if "features" not in data:

            return jsonify({
                "error": "Missing 'features' in request"
            }), 400

        features = data["features"]

        # -------------------------------------------------
        # Check number of features
        # -------------------------------------------------

        if len(features) != 4:

            return jsonify({
                "error": "Exactly 4 features are required"
            }), 400

        # -------------------------------------------------
        # Make prediction
        # -------------------------------------------------

        prediction = model.predict(
            [features]
        )[0]

        # -------------------------------------------------
        # Prediction probability
        # -------------------------------------------------

        probabilities = model.predict_proba(
            [features]
        )[0]

        # -------------------------------------------------
        # Get class
        # -------------------------------------------------

        predicted_class = class_names[
            prediction
        ]

        confidence = float(
            max(probabilities)
        )

        # -------------------------------------------------
        # Count successful prediction
        # -------------------------------------------------

        PREDICTIONS.inc()

        # -------------------------------------------------
        # Record request latency
        # -------------------------------------------------

        PREDICTION_LATENCY.observe(
            time.time() - start_time
        )

        # -------------------------------------------------
        # Return prediction
        # -------------------------------------------------

        return jsonify({

            "prediction": int(prediction),

            "class": predicted_class,

            "confidence": round(
                confidence,
                4
            )
        })

    except Exception as e:

        # Record latency even if request fails
        PREDICTION_LATENCY.observe(
            time.time() - start_time
        )

        return jsonify({
            "error": str(e)
        }), 400


# =========================================================
# 8. PROMETHEUS METRICS ENDPOINT
# =========================================================

@app.route("/metrics", methods=["GET"])
def metrics():

    return generate_latest(), 200, {
        "Content-Type": CONTENT_TYPE_LATEST
    }


# =========================================================
# 9. RUN FLASK APPLICATION
# =========================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=8000,
        debug=True
    )