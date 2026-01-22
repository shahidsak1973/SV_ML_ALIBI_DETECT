from flask import Flask, render_template, request
import joblib
import numpy as np
from alibi_detect.cd import KSDrift

app = Flask(__name__)

# --------------------------------------------------
# Load trained model
# --------------------------------------------------
model = joblib.load("artifacts/models/model.pkl")

# --------------------------------------------------
# Load reference data (NumPy - SAFE)
# --------------------------------------------------
X_ref = np.load("artifacts/processed/X_train.npy")


# --------------------------------------------------
# Initialize drift detector
# --------------------------------------------------
drift_detector = KSDrift(
    X_ref,          # positional argument (NOT keyword)
    p_val=0.05
)

# --------------------------------------------------
# Home route
# --------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    drift_detected = None
    p_values = None

    if request.method == "POST":
        # -----------------------------
        # Read input features
        # -----------------------------
        sepal_length = float(request.form["SepalLengthCm"])
        sepal_width = float(request.form["SepalWidthCm"])
        petal_length = float(request.form["PetalLengthCm"])
        petal_width = float(request.form["PetalWidthCm"])

        input_data = np.array([[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]])

        # -----------------------------
        # Model prediction
        # -----------------------------
        prediction = model.predict(input_data)[0]

        # -----------------------------
        # SINGLE-POINT DRIFT TEST
        # (fake batch for testing)
        # -----------------------------
        TEST_BATCH_SIZE = 50
        test_batch = np.repeat(input_data, repeats=TEST_BATCH_SIZE, axis=0)

        drift_result = drift_detector.predict(
            test_batch,
            drift_type="batch"
        )

        drift_detected = bool(drift_result["data"]["is_drift"])
        p_values = drift_result["data"]["p_val"]

        # Debug logs
        print("🚨 Drift detected:", drift_detected)
        print("📊 Feature p-values:", p_values)

    return render_template(
        "index.html",
        prediction=prediction,
        drift_detected=drift_detected,
        p_values=p_values
    )

# --------------------------------------------------
# Run app
# --------------------------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
