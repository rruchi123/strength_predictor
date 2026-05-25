from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import pandas as pd
import joblib
import os
from pathlib import Path

from src.data_loader import load_data
from src.train import get_models


def train_and_evaluate(
        X,
        y,
        target_name
):

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42
    )

    models = get_models()

    best_score = -999
    best_model = None
    model_metrics = {}

    print(f"\\n===== Predicting {target_name} =====")

    for name, model in models.items():

        model.fit(X_train, y_train)

        preds = model.predict(X_test)

        r2 = r2_score(y_test, preds)
        mse = mean_squared_error(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = mse ** 0.5

        percentage = r2 * 100

        print(f"{name}: {percentage:.2f}%")

        model_metrics[name] = {
            'R2': r2,
            'R2_Percentage': percentage,
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae
        }

        if r2 > best_score:
            best_score = r2
            best_model = model
            best_model_name = name
            best_predictions = preds
            best_y_test = y_test

    print(
        f"\\nBest model for {target_name}: "
        f"{type(best_model).__name__}"
    )

    print(
        f"Accuracy: {best_score * 100:.2f}%"
    )

    joblib.dump(
        best_model,
        f"models/{target_name}_model.pkl"
    )

    joblib.dump(
        scaler,
        f"models/{target_name}_scaler.pkl"
    )

    return {
        'model': best_model,
        'scaler': scaler,
        'target_name': target_name,
        'best_model_name': best_model_name,
        'model_metrics': model_metrics,
        'predictions': best_predictions,
        'actual': best_y_test,
        'best_score': best_score
    }


def generate_html_report(all_results):
    """Generate comprehensive HTML report of all models"""
    
    os.makedirs('outputs/reports', exist_ok=True)
    
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Model Training Report - Strength Prediction</title>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
                color: #f1f5f9;
                padding: 40px 20px;
            }
            .container {
                max-width: 1200px;
                margin: 0 auto;
            }
            h1 {
                text-align: center;
                margin-bottom: 10px;
                font-size: 2.5em;
                background: linear-gradient(135deg, #3b82f6, #06b6d4);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }
            .subtitle {
                text-align: center;
                color: #cbd5e1;
                margin-bottom: 40px;
                font-size: 1.1em;
            }
            .section {
                background: rgba(30, 41, 59, 0.5);
                border: 1px solid rgba(59, 130, 246, 0.2);
                border-radius: 12px;
                padding: 30px;
                margin-bottom: 30px;
                backdrop-filter: blur(10px);
            }
            h2 {
                color: #3b82f6;
                margin-bottom: 20px;
                font-size: 1.8em;
                border-bottom: 2px solid rgba(59, 130, 246, 0.3);
                padding-bottom: 10px;
            }
            .metrics-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                gap: 20px;
                margin-top: 20px;
            }
            .metric-card {
                background: rgba(15, 23, 42, 0.6);
                border: 1px solid rgba(59, 130, 246, 0.3);
                border-radius: 8px;
                padding: 20px;
                text-align: center;
            }
            .metric-value {
                font-size: 2em;
                font-weight: bold;
                color: #3b82f6;
                margin: 10px 0;
            }
            .metric-label {
                color: #94a3b8;
                font-size: 0.9em;
            }
            table {
                width: 100%;
                border-collapse: collapse;
                margin-top: 20px;
            }
            th {
                background: rgba(59, 130, 246, 0.2);
                padding: 12px;
                text-align: left;
                color: #3b82f6;
                border-bottom: 2px solid rgba(59, 130, 246, 0.3);
            }
            td {
                padding: 12px;
                border-bottom: 1px solid rgba(59, 130, 246, 0.1);
            }
            tr:hover {
                background: rgba(59, 130, 246, 0.1);
            }
            .best-model {
                background: rgba(6, 182, 212, 0.1);
                border-left: 4px solid #06b6d4;
            }
            .footer {
                text-align: center;
                margin-top: 40px;
                color: #64748b;
                font-size: 0.9em;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Strength Prediction Model Report</h1>
            <p class="subtitle">Comprehensive Model Performance Analysis</p>
    """
    
    for result in all_results:
        target = result['target_name']
        best_name = result['best_model_name']
        best_score = result['best_score']
        metrics = result['model_metrics']
        
        html_content += f"""
            <div class="section">
                <h2>{target} Prediction Model</h2>
                <div class="metrics-grid">
                    <div class="metric-card">
                        <div class="metric-label">Best Model</div>
                        <div class="metric-value">{best_name}</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-label">R² Score</div>
                        <div class="metric-value">{best_score*100:.2f}%</div>
                    </div>
                </div>
                
                <h3 style="margin-top: 30px; color: #94a3b8; font-size: 1.2em;">Model Comparison</h3>
                <table>
                    <thead>
                        <tr>
                            <th>Model Name</th>
                            <th>R² Score</th>
                            <th>RMSE</th>
                            <th>MAE</th>
                        </tr>
                    </thead>
                    <tbody>
        """
        
        for model_name, metric_data in sorted(metrics.items(), key=lambda x: x[1]['R2'], reverse=True):
            best_class = " best-model" if model_name == best_name else ""
            html_content += f"""
                        <tr{best_class}>
                            <td><strong>{model_name}</strong></td>
                            <td>{metric_data['R2_Percentage']:.2f}%</td>
                            <td>{metric_data['RMSE']:.4f}</td>
                            <td>{metric_data['MAE']:.4f}</td>
                        </tr>
            """
        
        html_content += """
                    </tbody>
                </table>
            </div>
        """
    
    html_content += """
            <div class="footer">
                <p>Generated Report | Model Training Complete</p>
            </div>
        </div>
    </body>
    </html>
    """
    
    with open('outputs/reports/model_report.html', 'w') as f:
        f.write(html_content)
    
    print("✓ HTML Report generated: outputs/reports/model_report.html")


def generate_csv_predictions(all_results):
    """Generate CSV files with predictions"""
    
    os.makedirs('outputs/reports', exist_ok=True)
    
    for result in all_results:
        target = result['target_name']
        predictions = result['predictions']
        actual = result['actual']
        
        # Calculate errors
        errors = actual - predictions
        abs_errors = abs(errors)
        
        df_predictions = pd.DataFrame({
            'Actual': actual,
            'Predicted': predictions,
            'Error': errors,
            'Absolute_Error': abs_errors,
            'Percentage_Error': (abs_errors / actual * 100).round(4)
        }).reset_index(drop=True)
        
        # Add summary row
        summary_df = pd.DataFrame({
            'Actual': ['MEAN', 'STD', 'MIN', 'MAX'],
            'Predicted': [
                predictions.mean(),
                predictions.std(),
                predictions.min(),
                predictions.max()
            ],
            'Error': [
                errors.mean(),
                errors.std(),
                errors.min(),
                errors.max()
            ],
            'Absolute_Error': [
                abs_errors.mean(),
                abs_errors.std(),
                abs_errors.min(),
                abs_errors.max()
            ],
            'Percentage_Error': [
                (abs_errors / actual * 100).mean(),
                (abs_errors / actual * 100).std(),
                (abs_errors / actual * 100).min(),
                (abs_errors / actual * 100).max()
            ]
        })
        
        df_predictions = pd.concat([df_predictions, summary_df], ignore_index=True)
        
        csv_path = f'outputs/reports/{target}_predictions.csv'
        df_predictions.to_csv(csv_path, index=False)
        
        print(f"✓ CSV Predictions generated: {csv_path}")


def main():

    df = load_data()

    # Remove unnecessary columns
    df = df.drop(
        columns=[
            'S.No',
            'Ramp rate, mm/min'
        ],
        errors='ignore'
    )

    all_results = []

    # ==========================
    # MODEL 1: Predict Strength
    # ==========================

    X_strength = df[[
        'Temperature (Celsius)',
        'Time (minutes)',
        'B(mm)',
        'D(mm)',
        'P, (KN)'
    ]]

    y_strength = df['Strength']

    result_strength = train_and_evaluate(
        X_strength,
        y_strength,
        "Strength"
    )
    all_results.append(result_strength)

    # ==========================
    # MODEL 2: Predict P
    # ==========================

    X_p = df[[
        'Temperature (Celsius)',
        'Time (minutes)',
        'B(mm)',
        'D(mm)',
        'Strength'
    ]]

    y_p = df['P, (KN)']

    result_p = train_and_evaluate(
        X_p,
        y_p,
        "P"
    )
    all_results.append(result_p)

    # ==========================
    # GENERATE REPORTS
    # ==========================
    
    print("\n===== Generating Reports =====")
    generate_html_report(all_results)
    generate_csv_predictions(all_results)
    print("\n✓ All reports generated successfully!")


if __name__ == "__main__":
    main()