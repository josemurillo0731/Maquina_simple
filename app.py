import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# Funciones auxiliares
# -------------------------------
def perceptron_output(x1, x2, w1, w2, bias):
    return 1 if (w1*x1 + w2*x2 + bias) > 0 else 0

def clasificar_imagen(img, pesos, threshold):
    score = np.sum(img * pesos)
    decision = "✅ Es una T" if score > threshold else "❌ No es una T"
    return score, decision

# -------------------------------
# Configuración de la App
# -------------------------------
st.set_page_config(page_title="Proyecto Integrador", layout="wide")
st.markdown("<h1 style='text-align: center; color: #4CAF50;'>🌟 Proyecto Integrador 🌟</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align: center; color: gray;'>Reconocimiento de Patrones con Máquinas Simples</h3>", unsafe_allow_html=True)
st.divider()

# -------------------------------
# Tabs principales
# -------------------------------
tab1, tab2, tab3 = st.tabs(["🧩 Perceptrón Gamificado", "🎛️ Máquina de Puntuación", "🔤 Clasificador de la T"])

# -------------------------------
# TAB 1: Perceptrón Gamificado
# -------------------------------
with tab1:
    st.subheader("Tarea 1 – Perceptrón Gamificado")
    st.write("Ajusta los parámetros y observa cómo cambia la salida del perceptrón y su frontera de decisión.")

    col1, col2 = st.columns(2)
    with col1:
        x1 = st.checkbox("Entrada x1", value=False)
        x2 = st.checkbox("Entrada x2", value=False)

        w1 = st.slider("⚖️ Peso w1", -5.0, 5.0, 1.0)
        w2 = st.slider("⚖️ Peso w2", -5.0, 5.0, 1.0)
        bias = st.slider("⚖️ Bias", -5.0, 5.0, 0.0)

        salida = perceptron_output(int(x1), int(x2), w1, w2, bias)
        st.success(f"🔎 Salida del perceptrón: {salida}")

    with col2:
        st.subheader("📈 Frontera de decisión")
        fig, ax = plt.subplots()
        X_vals = np.linspace(-1, 2, 100)
        Y_vals = -(w1*X_vals + bias)/w2 if w2 != 0 else np.zeros_like(X_vals)
        ax.plot(X_vals, Y_vals, label="Frontera de decisión", color="green")
        ax.set_xlim(-1, 2)
        ax.set_ylim(-1, 2)
        ax.scatter([0,1],[0,0], c="red", label="Ejemplos")
        ax.scatter([0,1],[1,1], c="blue")
        ax.legend()
        st.pyplot(fig)

# -------------------------------
# TAB 2: Máquina de Puntuación
# -------------------------------
with tab2:
    st.subheader("Tarea 2 – Máquina de Puntuación")
    st.write("Asigna pesos a cada pixel y observa cómo cambia el puntaje de las imágenes.")

    imagenes_T = [
        np.array([[1,1,1],[0,1,0],[0,1,0]]),
        np.array([[1,1,1],[0,1,0],[0,1,0]]),
        np.array([[1,1,1],[0,1,0],[0,1,0]])
    ]

    imagenes_noT = [
        np.array([[0,1,0],[1,1,1],[0,1,0]]),
        np.array([[1,0,1],[0,1,0],[1,0,1]]),
        np.array([[0,0,0],[1,1,1],[0,0,0]])
    ]

    st.subheader("⚖️ Ajusta los pesos")
    pesos = []
    for i in range(3):
        fila = []
        for j in range(3):
            fila.append(st.slider(f"Peso ({i},{j})", -5, 5, 1, key=f"tab2_{i}_{j}"))
        pesos.append(fila)
    pesos = np.array(pesos)

    st.subheader("📊 Evaluación de ejemplos")
    for idx, img in enumerate(imagenes_T):
        score = np.sum(img * pesos)
        st.info(f"Ejemplo T {idx+1}: Score={score}")

    for idx, img in enumerate(imagenes_noT):
        score = np.sum(img * pesos)
        st.warning(f"Ejemplo No-T {idx+1}: Score={score}")

# -------------------------------
# TAB 3: Clasificador de la T
# -------------------------------
with tab3:
    st.subheader("Tarea 3 – Clasificador de la T")
    st.write("Configura los pesos y el threshold para que la máquina decida si una imagen es una T o no.")

    st.subheader("⚖️ Ajusta los pesos")
    pesos = []
    for i in range(3):
        fila = []
        for j in range(3):
            fila.append(st.slider(f"Peso ({i},{j})", -5, 5, 1, key=f"tab3_{i}_{j}"))
        pesos.append(fila)
    pesos = np.array(pesos)

    threshold = st.slider("📏 Threshold", -10, 20, 5)

    st.subheader("📊 Evaluación de ejemplos")
    for idx, img in enumerate(imagenes_T):
        score, decision = clasificar_imagen(img, pesos, threshold)
        st.success(f"Ejemplo T {idx+1}: Score={score}, Decisión={decision}")

    for idx, img in enumerate(imagenes_noT):
        score, decision = clasificar_imagen(img, pesos, threshold)
        st.error(f"Ejemplo No-T {idx+1}: Score={score}, Decisión={decision}")
