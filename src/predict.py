import pandas as pd
import joblib


def predict_values(input_data):

    model = joblib.load('models/best_model.pkl')

    scaler = joblib.load('models/scaler.pkl')

    df = pd.DataFrame([input_data])

    scaled = scaler.transform(df)

    prediction = model.predict(scaled)

    return {
        "Predicted_P(KN)": prediction[0][0],
        "Predicted_Strength": prediction[0][1]
    }


if __name__ == '__main__':

    sample = {
        'Temperature (Celsius)': 800,
        'Time (minutes)': 60,
        'B(mm)': 20,
        'D(mm)': 15
    }

    result = predict_values(sample)

    print(result)