import streamlit as st
import pandas as pd
import plotly.express as px
import pickle

st.set_page_config(page_title="Credit Risk Predictor", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv("credit_risk_dataset.csv")
    return df

@st.cache_resource
def load_model():
    with open('credit_risk_model.pkl', 'rb') as f:
        return pickle.load(f)

df = load_data()
model = load_model()

st.title("Модель оцінки кредитних ризиків (Credit Risk Predictor)")
st.markdown("""
Цей додаток використовує модель **Random Forest** для прогнозування того, чи поверне клієнт кредит.
Зліва в боковій панелі ви можете ввести параметри нового клієнта, а на цій сторінці ознайомитись із даними та аналітикою.
""")

tab1, tab2, tab3 = st.tabs(["Аналіз даних", "Метрики моделі", "Нове передбачення (Інструкція)"])

with tab1:
    st.subheader("Розвідувальний аналіз даних (EDA)")
    
    col1, col2 = st.columns(2)
    with col1:
        fig1 = px.histogram(df, x="person_age", color="loan_status", 
                            title="Розподіл віку клієнтів за статусом кредиту",
                            labels={'person_age':'Вік', 'loan_status':'Статус (1 - Дефолт)'},
                            nbins=40)
        fig1.update_xaxes(range=[18, 70])
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        fig2 = px.box(df, x="loan_intent", y="loan_amnt", color="loan_status",
                      title="Сума кредиту в залежності від мети")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Огляд датасету")
    st.dataframe(df.head(10))

with tab2:
    st.subheader("Результати роботи моделі")
    st.markdown("""
    Модель була натренована на 32,581 записах із використанням **RandomForestClassifier**. 
    Категоріальні ознаки оброблені через `OneHotEncoder`, пропуски заповнені медіаною, а числові дані відмасштабовано `StandardScaler`.
    """)
    
    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric(label="Загальна точність (Accuracy)", value="93.7%")
    col_m2.metric(label="Precision (Клас 1 - Ризик)", value="97.0%")
    col_m3.metric(label="Recall (Клас 1 - Ризик)", value="73.0%")


st.sidebar.header("Введення даних клієнта")

age = st.sidebar.slider("Вік", 18, 80, 25)
income = st.sidebar.number_input("Річний дохід ($)", min_value=1000, max_value=2000000, value=50000)
home_ownership = st.sidebar.selectbox("Власність житла", df['person_home_ownership'].dropna().unique())
emp_length = st.sidebar.number_input("Стаж роботи (років)", min_value=0.0, max_value=60.0, value=5.0)

loan_intent = st.sidebar.selectbox("Мета кредиту", df['loan_intent'].dropna().unique())
loan_grade = st.sidebar.selectbox("Кредитний рейтинг", sorted(df['loan_grade'].dropna().unique()))
loan_amnt = st.sidebar.number_input("Сума кредиту ($)", min_value=500, max_value=100000, value=10000)
loan_int_rate = st.sidebar.slider("Відсоткова ставка (%)", 5.0, 25.0, 10.0)

default_on_file = st.sidebar.radio("Чи були дефолти раніше?", ['N', 'Y'])
cred_hist_length = st.sidebar.slider("Тривалість кредитної історії (років)", 0, 30, 3)

with tab3:
    st.info("Заповніть форму в боковій панелі (Sidebar) зліва та натисніть кнопку 'Отримати прогноз'!")
    
    if st.sidebar.button("Отримати прогноз "):
        input_data = pd.DataFrame({
            'person_age': [age],
            'person_income': [income],
            'person_home_ownership': [home_ownership],
            'person_emp_length': [emp_length],
            'loan_intent': [loan_intent],
            'loan_grade': [loan_grade],
            'loan_amnt': [loan_amnt],
            'loan_int_rate': [loan_int_rate],
            'loan_percent_income': [loan_amnt / income], 
            'cb_person_default_on_file': [default_on_file],
            'cb_person_cred_hist_length': [cred_hist_length]
        })
        
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1] 

        st.markdown("### Результат прогнозу:")
        if prediction == 1:
            st.error(f"**Високий ризик дефолту!**\n\nЙмовірність неповернення кредиту: **{probability*100:.1f}%**")
        else:
            st.success(f"**Низький ризик!** Кредит можна видавати.\n\nЙмовірність неповернення кредиту: **{probability*100:.1f}%**")