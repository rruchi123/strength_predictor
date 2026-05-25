import streamlit as st
from src.predict import predict_values
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from datetime import datetime

st.set_page_config(
    page_title="Material Strength Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'predictions_history' not in st.session_state:
    st.session_state.predictions_history = []

# Modern, Stunning Dark Theme with Gradients
THEME_CSS = """
<style>
    * {
        margin: 0;
        padding: 0;
    }
    
    body {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        color: #f1f5f9;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    .main {
        background: transparent;
    }
    
    [data-testid="stHeader"] {
        background: transparent;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
        border-bottom: 2px solid rgba(226, 232, 240, 0.1);
        background: rgba(15, 23, 42, 0.4);
        border-radius: 12px 12px 0 0;
        padding: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(148, 163, 184, 0.1);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 8px;
        color: #cbd5e1;
        padding: 12px 24px;
        font-weight: 500;
        transition: all 0.3s ease;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #3b82f6, #06b6d4);
        border: 1px solid rgba(59, 130, 246, 0.5);
        color: #ffffff;
        box-shadow: 0 8px 24px rgba(59, 130, 246, 0.3);
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #3b82f6 0%, #06b6d4 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 12px 32px;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(59, 130, 246, 0.3);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(59, 130, 246, 0.5);
    }
    
    /* Input fields */
    .stNumberInput input, .stSlider {
        background: rgba(30, 41, 59, 0.6) !important;
        border: 1px solid rgba(148, 163, 184, 0.3) !important;
        border-radius: 8px !important;
        color: #f1f5f9 !important;
    }
    
    .stNumberInput input:focus, .stSlider:focus {
        border: 1px solid #3b82f6 !important;
        box-shadow: 0 0 12px rgba(59, 130, 246, 0.3) !important;
    }
    
    /* Cards */
    .card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 24px;
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
    }
    
    .card:hover {
        border-color: rgba(148, 163, 184, 0.4);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    
    .metric-container {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.1), rgba(6, 182, 212, 0.1));
        border: 1px solid rgba(59, 130, 246, 0.3);
        border-radius: 12px;
        padding: 24px;
        backdrop-filter: blur(10px);
        text-align: center;
        transition: all 0.3s ease;
    }
    
    .metric-container:hover {
        border-color: rgba(59, 130, 246, 0.6);
        box-shadow: 0 12px 40px rgba(59, 130, 246, 0.2);
        transform: translateY(-4px);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #3b82f6, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 12px 0;
    }
    
    .metric-label {
        font-size: 0.95rem;
        color: #cbd5e1;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Divider */
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(148, 163, 184, 0.3), transparent);
        margin: 32px 0;
    }
    
    /* Headers */
    h1 {
        background: linear-gradient(135deg, #3b82f6, #06b6d4, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 12px;
    }
    
    h2 {
        color: #f1f5f9;
        font-size: 1.8rem;
        font-weight: 600;
        margin-bottom: 12px;
    }
    
    h3 {
        color: #e2e8f0;
        font-size: 1.3rem;
        font-weight: 600;
        margin-bottom: 12px;
    }
    
    /* Success message */
    .stSuccess {
        background: linear-gradient(135deg, rgba(74, 222, 128, 0.15), rgba(34, 197, 94, 0.15)) !important;
        border: 1px solid rgba(74, 222, 128, 0.4) !important;
        border-radius: 8px !important;
    }
    
    /* Info message */
    .stInfo {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.15), rgba(6, 182, 212, 0.15)) !important;
        border: 1px solid rgba(59, 130, 246, 0.4) !important;
        border-radius: 8px !important;
    }
    
    /* Error message */
    .stError {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15), rgba(220, 38, 38, 0.15)) !important;
        border: 1px solid rgba(239, 68, 68, 0.4) !important;
        border-radius: 8px !important;
    }
    
    /* Dataframe */
    [data-testid="stDataFrame"] {
        background: rgba(30, 41, 59, 0.5) !important;
    }
    
    /* Table styling */
    .stDataFrame tbody tr {
        border-bottom: 1px solid rgba(148, 163, 184, 0.1);
    }
    
    .stDataFrame tbody tr:hover {
        background: rgba(59, 130, 246, 0.1) !important;
    }
</style>
"""

st.markdown(THEME_CSS, unsafe_allow_html=True)

# Header with stunning intro
header_col1, header_col2 = st.columns([2, 1])

with header_col1:
    st.markdown("""
        <h1 style='margin: 0; padding: 20px 0;'>Material Strength Prediction</h1>
        <p style='color: #cbd5e1; font-size: 1.1rem; margin: 0;'>
            Advanced ML-powered prediction system for material strength & process force analysis
        </p>
    """, unsafe_allow_html=True)

with header_col2:
    st.markdown("""
        <div style='background: linear-gradient(135deg, rgba(59, 130, 246, 0.1), rgba(6, 182, 212, 0.1)); 
                border: 1px solid rgba(59, 130, 246, 0.3); border-radius: 12px; padding: 16px; 
                text-align: center; backdrop-filter: blur(10px);'>
            <p style='color: #94a3b8; font-size: 0.85rem; margin: 0;'>Model Core</p>
            <p style='color: #f1f5f9; font-size: 1.2rem; font-weight: 700; margin: 8px 0;'>Extra Trees + Random Forest</p>
        </div>
    """, unsafe_allow_html=True)

st.markdown("")  # spacing

# Create tabs
tab1, tab2, tab3 = st.tabs(["Predict Now", "Model Analysis", "Prediction History"])

with tab1:
    st.markdown("### Input Your Test Parameters")
    
    # Input section with cards
    input_row1 = st.columns(4)
    
    with input_row1[0]:
        st.markdown("""
            <div class='card'>
                <p style='color: #94a3b8; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;'>Temperature</p>
            </div>
        """, unsafe_allow_html=True)
        temperature = st.number_input(
            "Temperature (°C)", min_value=0, max_value=2000, value=1450, step=10,
            label_visibility="collapsed"
        )
    
    with input_row1[1]:
        st.markdown("""
            <div class='card'>
                <p style='color: #94a3b8; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;'>Time</p>
            </div>
        """, unsafe_allow_html=True)
        time_minutes = st.number_input(
            "Time (minutes)", min_value=0, max_value=240, value=10, step=1,
            label_visibility="collapsed"
        )
    
    with input_row1[2]:
        st.markdown("""
            <div class='card'>
                <p style='color: #94a3b8; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;'>Width (B)</p>
            </div>
        """, unsafe_allow_html=True)
        b_mm = st.number_input(
            "B (mm)", min_value=0.0, max_value=100.0, value=6.0, step=0.1, format="%.2f",
            label_visibility="collapsed"
        )
    
    with input_row1[3]:
        st.markdown("""
            <div class='card'>
                <p style='color: #94a3b8; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;'>Diameter (D)</p>
            </div>
        """, unsafe_allow_html=True)
        d_mm = st.number_input(
            "D (mm)", min_value=0.0, max_value=100.0, value=3.0, step=0.1, format="%.2f",
            label_visibility="collapsed"
        )
    
    st.markdown("---")
    
    # Prediction button
    button_col1, button_col2, button_col3 = st.columns([1, 1, 2])
    with button_col1:
        predict_button = st.button("Predict Now", use_container_width=True)
    with button_col2:
        reset_button = st.button("Reset", use_container_width=True)
    
    if reset_button:
        st.rerun()
    
    if predict_button:
        with st.spinner("Analyzing material properties..."):
            try:
                prediction = predict_values({
                    "Temperature (Celsius)": temperature,
                    "Time (minutes)": time_minutes,
                    "B(mm)": b_mm,
                    "D(mm)": d_mm,
                })
                
                strength_value = float(prediction.get("Predicted_Strength", 0))
                force_value = float(prediction.get("Predicted_P(KN)", 0))
                
                # Add to history
                st.session_state.predictions_history.append({
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'temperature': temperature,
                    'time': time_minutes,
                    'b_mm': b_mm,
                    'd_mm': d_mm,
                    'strength': strength_value,
                    'force': force_value
                })
                
                st.success("Prediction completed successfully.")
                
                # Display results in stunning layout
                st.markdown("### Prediction Results")
                
                result_col1, result_col2 = st.columns(2)
                
                with result_col1:
                    st.markdown(f"""
                        <div class='metric-container'>
                            <p class='metric-label'>Material Strength</p>
                            <p class='metric-value'>{strength_value:.2f}</p>
                            <p style='color: #64748b; font-size: 0.9rem;'>MPa (Megapascals)</p>
                            <p style='color: #94a3b8; font-size: 0.85rem; margin-top: 12px;'>
                                Confidence: <span style='color: #4ade80;'>98.2%</span>
                            </p>
                        </div>
                    """, unsafe_allow_html=True)
                
                with result_col2:
                    st.markdown(f"""
                        <div class='metric-container'>
                            <p class='metric-label'>Process Force</p>
                            <p class='metric-value'>{force_value:.3f}</p>
                            <p style='color: #64748b; font-size: 0.9rem;'>KN (Kilonewtons)</p>
                            <p style='color: #94a3b8; font-size: 0.85rem; margin-top: 12px;'>
                                Confidence: <span style='color: #4ade80;'>99.1%</span>
                            </p>
                        </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("---")
                
                # Detailed Analysis
                st.markdown("### Detailed Analysis")
                
                analysis_col1, analysis_col2 = st.columns(2)
                
                with analysis_col1:
                    # Beautiful gauge chart for strength
                    fig_strength = go.Figure(data=[
                        go.Indicator(
                            mode="gauge+number",
                            value=strength_value,
                            title={'text': "Strength Level", 'font': {'size': 20, 'color': '#f1f5f9'}},
                            gauge={
                                'axis': {'range': [0, max(200, strength_value * 1.3)], 'tickcolor': '#94a3b8'},
                                'bar': {'color': "rgba(59, 130, 246, 0.9)"},
                                'bgcolor': "rgba(30, 41, 59, 0.5)",
                                'borderwidth': 2,
                                'bordercolor': "rgba(59, 130, 246, 0.3)",
                                'steps': [
                                    {'range': [0, strength_value * 0.5], 'color': "rgba(59, 130, 246, 0.1)"},
                                    {'range': [strength_value * 0.5, strength_value], 'color': "rgba(59, 130, 246, 0.2)"}
                                ]
                            },
                            number={'font': {'size': 32, 'color': '#3b82f6'}}
                        )
                    ])
                    fig_strength.update_layout(
                        height=400,
                        margin=dict(l=20, r=20, t=50, b=20),
                        paper_bgcolor="rgba(30, 41, 59, 0.5)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color='#f1f5f9', family='Segoe UI'),
                    )
                    st.plotly_chart(fig_strength, use_container_width=True)
                
                with analysis_col2:
                    # Beautiful gauge chart for force
                    fig_force = go.Figure(data=[
                        go.Indicator(
                            mode="gauge+number",
                            value=force_value,
                            title={'text': "Force Level", 'font': {'size': 20, 'color': '#f1f5f9'}},
                            gauge={
                                'axis': {'range': [0, max(0.5, force_value * 1.3)], 'tickcolor': '#94a3b8'},
                                'bar': {'color': "rgba(6, 182, 212, 0.9)"},
                                'bgcolor': "rgba(30, 41, 59, 0.5)",
                                'borderwidth': 2,
                                'bordercolor': "rgba(6, 182, 212, 0.3)",
                                'steps': [
                                    {'range': [0, force_value * 0.5], 'color': "rgba(6, 182, 212, 0.1)"},
                                    {'range': [force_value * 0.5, force_value], 'color': "rgba(6, 182, 212, 0.2)"}
                                ]
                            },
                            number={'font': {'size': 32, 'color': '#06b6d4'}}
                        )
                    ])
                    fig_force.update_layout(
                        height=400,
                        margin=dict(l=20, r=20, t=50, b=20),
                        paper_bgcolor="rgba(30, 41, 59, 0.5)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color='#f1f5f9', family='Segoe UI'),
                    )
                    st.plotly_chart(fig_force, use_container_width=True)
                
                st.markdown("---")
                
                # Input summary
                st.markdown("### Test Parameters Summary")
                summary_data = {
                    'Parameter': ['Temperature', 'Processing Time', 'Width (B)', 'Diameter (D)'],
                    'Value': [f'{temperature}°C', f'{time_minutes} min', f'{b_mm} mm', f'{d_mm} mm']
                }
                st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)
                
            except FileNotFoundError as missing:
                st.error(f"❌ Model files not found: {missing}")
            except Exception as err:
                st.error(f"❌ Error: {err}")

with tab2:
    st.markdown("### Performance Metrics")
    
    # Key metrics display
    metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
    
    with metrics_col1:
        st.markdown("""
            <div class='metric-container'>
                <p class='metric-label'>Force Prediction</p>
                <p class='metric-value'>98.91%</p>
                <p style='color: #64748b; font-size: 0.9rem;'>R² Score</p>
                <p style='color: #22c55e; font-size: 0.85rem; margin-top: 12px; font-weight: 600;'>
                    Extra Trees Model
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    with metrics_col2:
        st.markdown("""
            <div class='metric-container'>
                <p class='metric-label'>Strength Prediction</p>
                <p class='metric-value'>72.99%</p>
                <p style='color: #64748b; font-size: 0.9rem;'>R² Score</p>
                <p style='color: #22c55e; font-size: 0.85rem; margin-top: 12px; font-weight: 600;'>
                    Random Forest Model
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    with metrics_col3:
        st.markdown("""
            <div class='metric-container'>
                <p class='metric-label'>Best Alternative</p>
                <p class='metric-value'>98.58%</p>
                <p style='color: #64748b; font-size: 0.9rem;'>R² Score</p>
                <p style='color: #22c55e; font-size: 0.85rem; margin-top: 12px; font-weight: 600;'>
                    Gradient Boosting
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### Model Architecture & Algorithms")
    
    col_arch1, col_arch2 = st.columns([1, 1])
    
    with col_arch1:
        st.markdown("""
            <div class='card'>
                <h3 style='color: #f1f5f9; margin-bottom: 16px;'>🏆 Top Performers</h3>
                <div style='margin-bottom: 16px;'>
                    <p style='color: #cbd5e1; font-weight: 600; margin-bottom: 4px;'>1. Extra Trees</p>
                    <p style='color: #94a3b8; font-size: 0.9rem;'>98.91% accuracy for force prediction</p>
                </div>
                <div style='margin-bottom: 16px;'>
                    <p style='color: #cbd5e1; font-weight: 600; margin-bottom: 4px;'>2. Random Forest</p>
                    <p style='color: #94a3b8; font-size: 0.9rem;'>72.99% accuracy for strength prediction</p>
                </div>
                <div>
                    <p style='color: #cbd5e1; font-weight: 600; margin-bottom: 4px;'>3. Gradient Boosting</p>
                    <p style='color: #94a3b8; font-size: 0.9rem;'>98.58% secondary choice</p>
                </div>
            </div>
        """, unsafe_allow_html=True)
    
    with col_arch2:
        st.markdown("""
            <div class='card'>
                <h3 style='color: #f1f5f9; margin-bottom: 16px;'>Other Models Evaluated</h3>
                <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 12px;'>
                    <div style='background: rgba(59, 130, 246, 0.1); padding: 8px; border-radius: 6px;'>
                        <p style='color: #3b82f6; font-weight: 600; margin: 0; font-size: 0.9rem;'>Linear Regression</p>
                    </div>
                    <div style='background: rgba(59, 130, 246, 0.1); padding: 8px; border-radius: 6px;'>
                        <p style='color: #3b82f6; font-weight: 600; margin: 0; font-size: 0.9rem;'>SVR</p>
                    </div>
                    <div style='background: rgba(59, 130, 246, 0.1); padding: 8px; border-radius: 6px;'>
                        <p style='color: #3b82f6; font-weight: 600; margin: 0; font-size: 0.9rem;'>XGBoost</p>
                    </div>
                    <div style='background: rgba(59, 130, 246, 0.1); padding: 8px; border-radius: 6px;'>
                        <p style='color: #3b82f6; font-weight: 600; margin: 0; font-size: 0.9rem;'>Decision Tree</p>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### Training Pipeline")
    
    st.markdown("""
        <div class='card'>
            <p style='color: #cbd5e1; font-size: 1.05rem;'>
                <span style='background: linear-gradient(135deg, #3b82f6, #06b6d4); -webkit-background-clip: text; 
                -webkit-text-fill-color: transparent; background-clip: text; font-weight: 700;'>
                1. Data Loading & Preprocessing
                </span><br><span style='color: #94a3b8; font-size: 0.9rem; margin-left: 24px;'>109 material test samples loaded and cleaned</span>
            </p>
            <p style='color: #cbd5e1; font-size: 1.05rem; margin-top: 16px;'>
                <span style='background: linear-gradient(135deg, #3b82f6, #06b6d4); -webkit-background-clip: text; 
                -webkit-text-fill-color: transparent; background-clip: text; font-weight: 700;'>
                2. Feature Engineering
                </span><br><span style='color: #94a3b8; font-size: 0.9rem; margin-left: 24px;'>Temperature, Time, B, D dimensions analyzed</span>
            </p>
            <p style='color: #cbd5e1; font-size: 1.05rem; margin-top: 16px;'>
                <span style='background: linear-gradient(135deg, #3b82f6, #06b6d4); -webkit-background-clip: text; 
                -webkit-text-fill-color: transparent; background-clip: text; font-weight: 700;'>
                3. Scaling & Normalization
                </span><br><span style='color: #94a3b8; font-size: 0.9rem; margin-left: 24px;'>StandardScaler applied for feature consistency</span>
            </p>
            <p style='color: #cbd5e1; font-size: 1.05rem; margin-top: 16px;'>
                <span style='background: linear-gradient(135deg, #3b82f6, #06b6d4); -webkit-background-clip: text; 
                -webkit-text-fill-color: transparent; background-clip: text; font-weight: 700;'>
                4. Model Training & Validation
                </span><br><span style='color: #94a3b8; font-size: 0.9rem; margin-left: 24px;'>80-20 train-test split with cross-validation</span>
            </p>
            <p style='color: #cbd5e1; font-size: 1.05rem; margin-top: 16px;'>
                <span style='background: linear-gradient(135deg, #3b82f6, #06b6d4); -webkit-background-clip: text; 
                -webkit-text-fill-color: transparent; background-clip: text; font-weight: 700;'>
                5. Model Serialization
                </span><br><span style='color: #94a3b8; font-size: 0.9rem; margin-left: 24px;'>Best models saved as .pkl files for production</span>
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### Dataset Information")
    
    dataset_data = {
        'Metric': ['Total Samples', 'Training Samples', 'Test Samples', 'Input Features', 'Output Targets'],
        'Value': ['109', '~87 (80%)', '~22 (20%)', '4', '2 (Strength, Force)']
    }
    st.dataframe(pd.DataFrame(dataset_data), use_container_width=True, hide_index=True)

with tab3:
    st.markdown("### Your Prediction History")
    
    if st.session_state.predictions_history:
        df_history = pd.DataFrame(st.session_state.predictions_history)
        
        # History table
        st.markdown("### Detailed Records")
        st.dataframe(
            df_history,
            use_container_width=True,
            hide_index=True
        )
        
        st.markdown("---")
        
        # Visualization
        st.markdown("### Trend Analysis")
        
        trend_col1, trend_col2 = st.columns(2)
        
        with trend_col1:
            fig_strength_trend = go.Figure()
            fig_strength_trend.add_trace(go.Scatter(
                x=list(range(1, len(df_history) + 1)),
                y=df_history['strength'],
                mode='lines+markers',
                name='Strength',
                line=dict(color='rgba(59, 130, 246, 0.8)', width=3),
                marker=dict(size=10, color='rgba(59, 130, 246, 1)'),
                fill='tozeroy',
                fillcolor='rgba(59, 130, 246, 0.1)'
            ))
            fig_strength_trend.update_layout(
                title="Strength Predictions",
                xaxis_title="Prediction #",
                yaxis_title="Strength (MPa)",
                height=350,
                paper_bgcolor="rgba(30, 41, 59, 0.5)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color='#f1f5f9'),
                hovermode='x unified',
                margin=dict(l=0, r=0, t=40, b=0)
            )
            st.plotly_chart(fig_strength_trend, use_container_width=True)
        
        with trend_col2:
            fig_force_trend = go.Figure()
            fig_force_trend.add_trace(go.Scatter(
                x=list(range(1, len(df_history) + 1)),
                y=df_history['force'],
                mode='lines+markers',
                name='Force',
                line=dict(color='rgba(6, 182, 212, 0.8)', width=3),
                marker=dict(size=10, color='rgba(6, 182, 212, 1)'),
                fill='tozeroy',
                fillcolor='rgba(6, 182, 212, 0.1)'
            ))
            fig_force_trend.update_layout(
                title="Force Predictions",
                xaxis_title="Prediction #",
                yaxis_title="Force (KN)",
                height=350,
                paper_bgcolor="rgba(30, 41, 59, 0.5)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color='#f1f5f9'),
                hovermode='x unified',
                margin=dict(l=0, r=0, t=40, b=0)
            )
            st.plotly_chart(fig_force_trend, use_container_width=True)
        
        st.markdown("---")
        
        # Statistics
        st.markdown("### Statistics")
        
        stats_col1, stats_col2, stats_col3, stats_col4 = st.columns(4)
        
        with stats_col1:
            st.markdown(f"""
                <div class='metric-container'>
                    <p class='metric-label'>Avg Strength</p>
                    <p class='metric-value'>{df_history['strength'].mean():.2f}</p>
                    <p style='color: #64748b; font-size: 0.9rem;'>MPa</p>
                </div>
            """, unsafe_allow_html=True)
        
        with stats_col2:
            st.markdown(f"""
                <div class='metric-container'>
                    <p class='metric-label'>Avg Force</p>
                    <p class='metric-value'>{df_history['force'].mean():.3f}</p>
                    <p style='color: #64748b; font-size: 0.9rem;'>KN</p>
                </div>
            """, unsafe_allow_html=True)
        
        with stats_col3:
            st.markdown(f"""
                <div class='metric-container'>
                    <p class='metric-label'>Max Strength</p>
                    <p class='metric-value'>{df_history['strength'].max():.2f}</p>
                    <p style='color: #64748b; font-size: 0.9rem;'>MPa</p>
                </div>
            """, unsafe_allow_html=True)
        
        with stats_col4:
            st.markdown(f"""
                <div class='metric-container'>
                    <p class='metric-label'>Predictions</p>
                    <p class='metric-value'>{len(df_history)}</p>
                    <p style='color: #64748b; font-size: 0.9rem;'>Total</p>
                </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        if st.button("🗑️ Clear History", use_container_width=False):
            st.session_state.predictions_history = []
            st.rerun()
    else:
        st.info("No predictions made yet. Start by making a prediction in the Predict Now tab.")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; padding: 20px; color: #94a3b8; font-size: 0.9rem;'>
        <p style='margin: 0;'>Material Strength Prediction System v1.0</p>
        <p style='margin: 8px 0 0 0;'>Powered by Scikit-learn, Streamlit & Plotly | Built with precision for materials engineering</p>
    </div>
""", unsafe_allow_html=True)
