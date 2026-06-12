# app.py
import streamlit as st
import pandas as pd
import numpy as np
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso

# Set page layout configuration
st.set_page_config(page_title="Mobile Price Predictor", page_icon="📱", layout="centered")

# --- DETECT FILE PATH AUTOMATICALLY ---
def find_cellphone_csv():
    possible_paths = [
        'Cellphone.csv',
        'Mobile_Price_Prediction/Cellphone.csv',
        '../Cellphone.csv',
        '../Mobile_Price_Prediction/Cellphone.csv'
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            return path
            
    for root, dirs, files in os.walk('.'):
        if 'Cellphone.csv' in files:
            return os.path.join(root, 'Cellphone.csv')
            
    return None

# --- AUTO-TRAIN MODEL & SCALER ---
@st.cache_resource
def get_trained_assets():
    csv_path = find_cellphone_csv()
    
    if csv_path is None:
        st.error("🚨 Critical Error: Could not find your data file anywhere in your project workspace directory!")
        st.stop()
        
    try:
        data = pd.read_csv(csv_path)
        
        # Clean up column names by stripping accidental blank spaces
        data.columns = data.columns.str.strip()
        
        # Remove Product_id and Price completely before setting up X
        cols_to_drop = ['Price']
        for col in data.columns:
            if 'product' in col.lower():
                cols_to_drop.append(col)
                
        X = data.drop(columns=cols_to_drop, errors='ignore')
        y = data['Price']

        # Split data exactly like the notebook configuration
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Look up actual column names from file dynamically based on text presence
        actual_sale_col = [c for c in X_train.columns if 'sale' in c.lower()][0]
        actual_weight_col = [c for c in X_train.columns if 'weight' in c.lower()][0]

        # Apply log transformations using the dynamically discovered column names
        X_train[actual_sale_col] = np.log1p(X_train[actual_sale_col])
        X_train[actual_weight_col] = np.log1p(X_train[actual_weight_col])

        # Fit the Scaler
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)

        # Train Lasso Model
        model = Lasso(alpha=1.0)
        model.fit(X_train_scaled, y_train)
        
        return model, scaler, list(X.columns)
    except Exception as e:
        st.error(f"Failed to read or process the data file at '{csv_path}'. Error detail: {e}")
        st.stop()

# Load assets
model, scaler, expected_columns = get_trained_assets()

# --- HEADER SECTION ---
st.title("📱 Mobile Price Prediction Engine")
st.markdown("""
    Welcome to the **Smart Valuation Portal**. This machine learning application utilizes an optimized **Lasso Regression algorithm** to evaluate hardware technical specifications and estimate a competitive, highly accurate retail market price.
""")
st.write("---")

# --- INPUT SECTION ---
st.subheader("⚙️ Configure Hardware Specifications")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Core Specifications**")
    ram = st.slider("RAM Capacity (GB)", min_value=0.5, max_value=8.0, value=3.0, step=0.5)
    internal_mem = st.selectbox("Internal Storage (GB)", options=[4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0], index=3)
    cpu_core = st.selectbox("CPU Cores", options=[1, 2, 4, 6, 8], index=2)
    cpu_freq = st.slider("CPU Clock Speed (GHz)", min_value=0.5, max_value=3.0, value=1.5, step=0.1)
    battery = st.number_input("Battery Capacity (mAh)", min_value=500, max_value=10000, value=3000, step=100)

with col2:
    st.markdown("**Build & Display Specifications**")
    resolution = st.slider("Screen Dimension Size (Inches)", min_value=3.0, max_value=12.0, value=5.2, step=0.1)
    ppi = st.number_input("Pixels Per Inch (PPI Density)", min_value=100, max_value=800, value=350, step=10)
    weight = st.number_input("Device Weight (Grams)", min_value=50, max_value=600, value=150, step=5)
    thickness = st.slider("Device Thickness (mm)", min_value=4.0, max_value=15.0, value=8.0, step=0.1)

st.markdown("**Camera & Market Logistics**")
col3, col4, col5 = st.columns(3)
with col3:
    RearCam = st.number_input("Rear Camera (MP)", min_value=0.0, max_value=108.0, value=13.0, step=1.0)
with col4:
    Front_Cam = st.number_input("Front Camera (MP)", min_value=0.0, max_value=8.0, value=5.0, step=1.0)
with col5:
    Sale = st.number_input("Expected Sales Volume Target", min_value=0, max_value=100000, value=500, step=10)

st.write("---")

# --- PREDICTION LOGIC ---
if st.button("🚀 Calculate Estimated Price", type="primary", use_container_width=True):
    
    # 1. Apply mathematical conversions to raw widget entries 
    transformed_sale = np.log1p(Sale)
    transformed_weight = np.log1p(weight)
    
    # 2. MATCH EXACT STRING FORMAT POOL
    # FIXED: Added 'resoloution' explicit mapping check to capture the CSV file typo path
    ui_values = {
        'sale': transformed_sale,
        'weight': transformed_weight,
        'resolution': resolution,
        'resoloution': resolution,
        'ppi': ppi,
        'cpu_core': cpu_core,
        'cpu_frequency': cpu_freq,
        'internal_memory': internal_mem,
        'ram': ram,
        'rear_cam': RearCam,
        'front_cam': Front_Cam,
        'battery': battery,
        'thickness': thickness
    }
    
    # 3. Form dataframe using precise character string cleaning 
    ordered_input_row = {}
    for actual_csv_col in expected_columns:
        clean_csv_key = actual_csv_col.lower().replace('_', '').replace(' ', '')
        
        found_match = False
        for ui_key, value in ui_values.items():
            clean_ui_key = ui_key.replace('_', '').replace(' ', '')
            
            if clean_csv_key == clean_ui_key or clean_csv_key in clean_ui_key or clean_ui_key in clean_csv_key:
                ordered_input_row[actual_csv_col] = value
                found_match = True
                break
                
        if not found_match and 'cam' in clean_csv_key:
            if 'rear' in clean_csv_key:
                ordered_input_row[actual_csv_col] = ui_values['rear_cam']
                found_match = True
            elif 'front' in clean_csv_key:
                ordered_input_row[actual_csv_col] = ui_values['front_cam']
                found_match = True
                
        if not found_match:
            st.error(f"Could not map dataset column '{actual_csv_col}' to any user input slider.")
            st.stop()
        
    input_data = pd.DataFrame([ordered_input_row])
    
    # 4. Standardize and Predict
    scaled_input = scaler.transform(input_data)
    predicted_price = model.predict(scaled_input)[0]
    
    # 5. Display Result UI
    st.success("### Calculation Complete!")
    if predicted_price < 0:
        predicted_price = 0
    st.metric(label="Estimated Retail Price Point Valuation", value=f"${predicted_price:,.2f}")
    st.balloons()