import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px

# ============================================================
# CONFIGURACIÓN DE LA PÁGINA
# ============================================================

st.set_page_config(
    page_title="Sistema de Detección de Fraude",
    page_icon="🔍",
    layout="wide"
)

# ============================================================
# CARGAR MODELOS Y CONFIGURACIONES
# ============================================================

@st.cache_resource
def load_models():
    log_reg = joblib.load('logistic_model.pkl')
    rf_model = joblib.load('random_forest_model.pkl')
    xgb_model = joblib.load('xgboost_model.pkl')
    scaler = joblib.load('scaler.pkl')
    le = joblib.load('label_encoder.pkl')
    feature_names = joblib.load('feature_names.pkl')
    class_indices = joblib.load('class_indices.pkl')
    configs = joblib.load('model_configs.pkl')
    
    return log_reg, rf_model, xgb_model, scaler, le, feature_names, class_indices, configs

log_reg, rf_model, xgb_model, scaler, le, feature_names, class_indices, configs = load_models()

# ============================================================
# FUNCIÓN DE PREDICCIÓN
# ============================================================

def predict_fraud(input_data, threshold_fraud, threshold_credit):
    # Escalar datos
    input_scaled = scaler.transform(input_data)
    
    # Obtener probabilidades
    log_proba = log_reg.predict_proba(input_scaled)[0]
    rf_proba = rf_model.predict_proba(input_scaled)[0]
    xgb_proba = xgb_model.predict_proba(input_scaled)[0]
    
    # Extraer índices
    fraud_idx_log = class_indices['fraud_idx_log']
    fraud_idx_rf = class_indices['fraud_idx_rf']
    fraud_idx_xgb = class_indices['fraud_idx_xgb']
    credit_idx_log = class_indices['credit_idx_log']
    credit_idx_rf = class_indices['credit_idx_rf']
    
    # Sistema de votación
    votos_fraud = 0
    if log_proba[fraud_idx_log] >= threshold_fraud:
        votos_fraud += 1
    if rf_proba[fraud_idx_rf] >= threshold_fraud:
        votos_fraud += 1
    if xgb_proba[fraud_idx_xgb] >= threshold_fraud:
        votos_fraud += 1
    
    # Decisión final
    if votos_fraud >= 1:
        prediction = 'fraud_risk'
        confidence = max(log_proba[fraud_idx_log], rf_proba[fraud_idx_rf], xgb_proba[fraud_idx_xgb])
    elif (log_proba[credit_idx_log] >= threshold_credit or 
          rf_proba[credit_idx_rf] >= threshold_credit):
        prediction = 'credit_risk'
        confidence = max(log_proba[credit_idx_log], rf_proba[credit_idx_rf])
    else:
        prediction = 'performing'
        confidence = 1 - max(log_proba[fraud_idx_log], rf_proba[fraud_idx_rf], xgb_proba[fraud_idx_xgb])
    
    return prediction, confidence, {
        'Logistic Regression': log_proba,
        'Random Forest': rf_proba,
        'XGBoost': xgb_proba
    }

# ============================================================
# INTERFAZ DE USUARIO
# ============================================================

st.title("🔍 Sistema de Detección de Fraude en Créditos")
st.markdown("---")

# Sidebar - Configuración
st.sidebar.header("⚙️ Configuración del Modelo")

config_option = st.sidebar.selectbox(
    "Selecciona una configuración:",
    ["Personalizado", "Máximo Recall", "Balanceado", "Conservador"]
)

if config_option == "Máximo Recall":
    threshold_fraud = configs['max_recall']['threshold_fraud']
    threshold_credit = configs['max_recall']['threshold_credit']
    st.sidebar.info(configs['max_recall']['description'])
elif config_option == "Balanceado":
    threshold_fraud = configs['balanced']['threshold_fraud']
    threshold_credit = configs['balanced']['threshold_credit']
    st.sidebar.info(configs['balanced']['description'])
elif config_option == "Conservador":
    threshold_fraud = configs['conservative']['threshold_fraud']
    threshold_credit = configs['conservative']['threshold_credit']
    st.sidebar.info(configs['conservative']['description'])
else:
    threshold_fraud = st.sidebar.slider("Threshold Fraude:", 0.0, 1.0, 0.20, 0.05)
    threshold_credit = st.sidebar.slider("Threshold Crédito:", 0.0, 1.0, 0.35, 0.05)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Métricas del Sistema")
st.sidebar.metric("Features", len(feature_names))
st.sidebar.metric("Modelos", "3 (Ensemble)")

# Tabs principales
tab1, tab2, tab3 = st.tabs(["🔮 Predicción", "📊 Análisis", "ℹ️ Info"])

# ============================================================
# TAB 1: PREDICCIÓN
# ============================================================

with tab1:
    st.header("Ingresar datos del crédito")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("💰 Datos Financieros")
        total_amount = st.number_input("Monto Total (€)", min_value=0.0, value=500.0)
        principal = st.number_input("Principal (€)", min_value=0.0, value=450.0)
        downpayment = st.number_input("Entrada (€)", min_value=0.0, value=50.0)
        num_instalments = st.number_input("Número de Cuotas", min_value=1, value=6)
    
    with col2:
        st.subheader("👤 Datos del Cliente")
        customer_age = st.number_input("Edad del Cliente", min_value=18, max_value=100, value=35)
        created_month = st.selectbox("Mes", list(range(1, 13)), index=0)
        created_day_of_week = st.selectbox("Día de la Semana", list(range(0, 7)), index=0)
    
    with col3:
        st.subheader("📱 Datos del Dispositivo")
        is_mobile = st.checkbox("Es móvil", value=True)
        is_tablet = st.checkbox("Es tablet", value=False)
        is_pc = st.checkbox("Es PC", value=False)
    
    if st.button("🚀 ANALIZAR CRÉDITO", type="primary", use_container_width=True):
        # Crear DataFrame con datos de entrada (valores dummy para simplificar)
        input_dict = {feature: 0 for feature in feature_names}
        
        # Actualizar con valores reales
        if 'total_amount' in input_dict:
            input_dict['total_amount'] = total_amount
        if 'financing_plan_principal' in input_dict:
            input_dict['financing_plan_principal'] = principal
        if 'financing_plan_downpayment_amount' in input_dict:
            input_dict['financing_plan_downpayment_amount'] = downpayment
        if 'financing_plan_num_instalments' in input_dict:
            input_dict['financing_plan_num_instalments'] = num_instalments
        if 'customer_age' in input_dict:
            input_dict['customer_age'] = customer_age
        if 'created_month' in input_dict:
            input_dict['created_month'] = created_month
        if 'created_day_of_week' in input_dict:
            input_dict['created_day_of_week'] = created_day_of_week
        if 'downpayment_ratio' in input_dict:
            input_dict['downpayment_ratio'] = downpayment / total_amount if total_amount > 0 else 0
        if 'principal_ratio' in input_dict:
            input_dict['principal_ratio'] = principal / total_amount if total_amount > 0 else 0
        
        input_df = pd.DataFrame([input_dict])
        
        # Predicción
        prediction, confidence, probas = predict_fraud(input_df, threshold_fraud, threshold_credit)
        
        st.markdown("---")
        st.header("🎯 RESULTADO DEL ANÁLISIS")
        
        # Mostrar resultado con colores
        if prediction == 'fraud_risk':
            st.error(f"⚠️ **RIESGO DE FRAUDE DETECTADO**")
            st.metric("Confianza", f"{confidence*100:.1f}%")
        elif prediction == 'credit_risk':
            st.warning(f"⚠️ **RIESGO DE CRÉDITO**")
            st.metric("Confianza", f"{confidence*100:.1f}%")
        else:
            st.success(f"✅ **CRÉDITO APROBADO**")
            st.metric("Confianza", f"{confidence*100:.1f}%")
        
        # Visualización de probabilidades
        st.markdown("### 📊 Probabilidades por Modelo")
        
        classes = ['Performing', 'Fraud Risk', 'Credit Risk']
        
        fig = go.Figure()
        fig.add_trace(go.Bar(name='Logistic Regression', x=classes, y=probas['Logistic Regression']))
        fig.add_trace(go.Bar(name='Random Forest', x=classes, y=probas['Random Forest']))
        fig.add_trace(go.Bar(name='XGBoost', x=classes, y=probas['XGBoost']))
        
        fig.update_layout(barmode='group', height=400, yaxis_title='Probabilidad')
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# TAB 2: ANÁLISIS
# ============================================================

with tab2:
    st.header("📊 Análisis de Configuraciones")
    
    st.markdown("""
    Este gráfico muestra el trade-off entre **Recall de Fraude** y **Accuracy General** 
    según diferentes configuraciones de threshold.
    """)
    
    # Crear datos para visualización
    thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
    recalls = [94.6, 86.5, 78.4, 73.0, 64.9, 64.9]
    accuracies = [21.7, 28.1, 31.5, 34.2, 36.0, 37.5]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=thresholds, y=recalls, mode='lines+markers', name='Recall Fraude (%)', line=dict(color='red', width=3)))
    fig.add_trace(go.Scatter(x=thresholds, y=accuracies, mode='lines+markers', name='Accuracy General (%)', line=dict(color='blue', width=3)))
    
    fig.update_layout(
        title='Trade-off: Recall vs Accuracy',
        xaxis_title='Threshold Fraude',
        yaxis_title='Porcentaje (%)',
        height=500
    )
    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# TAB 3: INFORMACIÓN
# ============================================================

with tab3:
    st.header("ℹ️ Información del Sistema")
    
    st.markdown("""
    ### 🎯 Objetivo
    Este sistema utiliza **3 modelos de Machine Learning** en conjunto (ensemble) para detectar:
    - **Fraude** (fraud_risk)
    - **Riesgo de crédito** (credit_risk)
    - **Créditos normales** (performing)
    
    ### 🤖 Modelos Utilizados
    1. **Logistic Regression** - Modelo lineal con class_weight balanced
    2. **Random Forest** - Ensemble de árboles de decisión
    3. **XGBoost** - Gradient Boosting optimizado
    
    ### ⚖️ Sistema de Votación
    - Si **al menos 1 modelo** detecta fraude (probabilidad > threshold), se clasifica como FRAUDE
    - Si ninguno detecta fraude pero detectan riesgo de crédito, se clasifica como RIESGO DE CRÉDITO
    - En caso contrario, se aprueba como PERFORMING
    
    ### 📊 Configuraciones Disponibles
    - **Máximo Recall**: Detecta 94.6% de fraudes pero con baja precisión
    - **Balanceado**: Balance entre recall (64.9%) y accuracy (37.5%)
    - **Conservador**: Mayor recall (78.4%) con accuracy moderada (31.5%)
    
    ### ⚠️ Limitaciones
    El dataset tiene muy pocos fraudes (0.74%), lo que dificulta alcanzar tanto alto recall como alta accuracy simultáneamente.
    """)

st.markdown("---")
st.markdown("Desarrollado para Bosonit | Data Science Challenge")