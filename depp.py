#!/usr/bin/env python
# coding: utf-8

# In[19]:


import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns


# In[20]:


# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Solar Power Prediction",
    page_icon="☀️",
    layout="wide"
)


# In[21]:


# ------------------ LOAD MODEL ------------------
with open("gbr_model.pkl", "rb") as f:
    model = pickle.load(f)


# In[22]:


# ------------------ LOAD DATA (FOR EDA) ------------------
@st.cache_data
def load_data():
    return pd.read_csv("solarpowergeneration.csv")
df = load_data()


# In[23]:


# ------------------ HEADER ------------------
st.title("☀️ Solar Power Generation App")
st.markdown(
    """
    An **end-to-end Machine Learning application** for predicting  
    solar power generation and exploring the underlying dataset.
    """
)


# In[24]:


# ------------------ TABS ------------------
tab1, tab2 = st.tabs(["🔮 Prediction", "📊 EDA Plots"])


# In[25]:


# TAB 1: PREDICTION
with tab1:
    st.subheader("🔧 Input Parameters")
    col1, col2, col3 = st.columns(3)

    with col1:
        distance_to_noon = st.slider(
            "Distance to Solar Noon",
            min_value=0.0,
            max_value=1.0,
            step=0.01,
            help="0 = exactly solar noon, higher values = further from noon"
        )

        temperature = st.slider(
            "Temperature (°C)",
            min_value=-10.0,
            max_value=50.0,
            step=0.5
        )

        humidity = st.slider(
            "Humidity",
            min_value=0.0,
            max_value=1.0,
            step=0.01
        )

    with col2:
        wind_speed = st.slider(
            "Wind Speed (m/s)",
            min_value=0.0,
            max_value=20.0,
            step=0.1
        )
    
        avg_wind_speed = st.slider(
            "Avg Wind Speed (Period)",
            min_value=0.0,
            max_value=20.0,
            step=0.1
        )
    
        wind_direction = st.slider(
            "Wind Direction (degrees)",
            min_value=0.0,
            max_value=360.0,
            step=1.0
        )
    with col3:
        sky_cover = st.slider(
            "Sky Cover",
            min_value=0.0,
            max_value=1.0,
            step=0.01,
            help="0 = clear sky, 1 = fully cloudy"
        )
    
        avg_pressure = st.slider(
            "Average Pressure (hPa)",
            min_value=980.0,
            max_value=1050.0,
            step=1.0
        )

    st.divider()

    if st.button("🚀 Predict Power Generation", use_container_width=True):

        # Night-time logic
        if distance_to_noon >= 0.9:
            prediction = 0.0
        else:
            input_data = np.array([[ 
                distance_to_noon,
                temperature,
                wind_direction,
                wind_speed,
                sky_cover,
                humidity,
                avg_wind_speed,
                avg_pressure
            ]])

            prediction = model.predict(input_data)[0]

        st.subheader("📊 Prediction Result")
        st.metric("Predicted Power Generated", f"{prediction:.2f} units")


# In[29]:


with tab2:
    st.subheader("📊 Exploratory Data Analysis")

    # ------------------ Plot 1: Target Distribution ------------------
    st.markdown("### 🔹 Distribution of Power Generated")
    fig1, ax1 = plt.subplots()
    sns.histplot(df["power-generated"], bins=30, kde=True, ax=ax1)
    ax1.set_xlabel("Power Generated")
    ax1.set_ylabel("Frequency")
    st.pyplot(fig1)

    # ------------------ Plot 2: Power vs Distance to Solar Noon ------------------
    st.markdown("### 🔹 Power vs Distance to Solar Noon")
    fig2, ax2 = plt.subplots()
    sns.scatterplot(
        x=df["distance-to-solar-noon"],
        y=df["power-generated"],
        alpha=0.5,
        ax=ax2
    )
    ax2.set_xlabel("Distance to Solar Noon")
    ax2.set_ylabel("Power Generated")
    st.pyplot(fig2)

    # ------------------ Plot 3: Correlation Heatmap ------------------
    st.markdown("### 🔹 Feature Correlation Heatmap")
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        df.corr(),
        cmap="coolwarm",
        annot=True,
        ax=ax3
    )
    st.pyplot(fig3)

    st.info(
        "These plots help understand feature relationships and justify model selection."
    )


# In[27]:


# ------------------ MODEL INFO ------------------
with st.expander("ℹ️ Model Information"):
    st.write("""
    - **Model**: Gradient Boosting Regressor  
    - **Problem Type**: Regression  
    - **Features Used**:
        - Distance to solar noon
        - Temperature
        - Wind direction
        - Wind speed
        - Sky cover
        - Humidity
        - Avg wind speed (period)
        - Avg pressure (period)
    """)


# In[28]:


# ------------------ FOOTER ------------------
st.caption("Developed as part of an end-to-end Machine Learning project 🚀")


# In[ ]:




