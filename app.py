from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load model
# model = joblib.load('production_model.pkl')
MODE_URL="https://drive.google.com/uc?id=1p5_C3YIYRnfGyJmOtkbsrtqwOatIQwDE"

@app.route('/')
def home():
    return "Housing ML API is Running!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Convert to DataFrame
        query_df = pd.DataFrame([data])

        prediction = model.predict(query_df)

        return jsonify({
            "prediction": float(prediction[0])
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run()