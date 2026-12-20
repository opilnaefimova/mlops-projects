import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title("Анализ предсказаний")

base_file = st.sidebar.file_uploader("Базовая выборка (CSV)", type="csv")
new_file = st.sidebar.file_uploader("Новая выборка (CSV)", type="csv")

if base_file is None:
    st.info("Загрузите CSV с колонкой predicted_price")
    st.stop()

base_df = pd.read_csv(base_file)

st.subheader("Базовая выборка")
st.write("Число объектов:", len(base_df))
st.dataframe(base_df["predicted_price"].describe().to_frame().T)

fig1, ax1 = plt.subplots()
ax1.hist(base_df["predicted_price"], bins=30)
ax1.set_title("Распределение предсказаний")
st.pyplot(fig1)

fig2, ax2 = plt.subplots()
ax2.boxplot(base_df["predicted_price"].dropna())
ax2.set_title("Boxplot")
st.pyplot(fig2)

if new_file is not None:
    new_df = pd.read_csv(new_file)

    st.subheader("Сравнение с новой выборкой")
    st.write("Число объектов (новая):", len(new_df))

    fig3, ax3 = plt.subplots()
    ax3.hist(base_df["predicted_price"], bins=30, alpha=0.5, label="Базовая", density=True)
    ax3.hist(new_df["predicted_price"], bins=30, alpha=0.5, label="Новая", density=True)
    ax3.legend()
    ax3.set_title("Сравнение распределений")
    st.pyplot(fig3)

