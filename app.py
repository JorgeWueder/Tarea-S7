import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
st.set_page_config(page_title="Procesamiento de Datasets en Machine Learning", layout="centered")
st.title("🧩 Procesamiento de Datasets en Machine Learning")
st.write("""
Aplicación interactiva desarrollada en **Streamlit** para aplicar las etapas del procesamiento
de datos: carga, exploración, limpieza, codificación, normalización y división en entrenamiento/prueba.
""")

st.sidebar.title("Selecciona un ejercicio")
option = st.sidebar.radio(
    "Elegir dataset:",
    ["Ejercicio 1 - Titanic", "Ejercicio 2 - Student Performance", "Ejercicio 3 - Iris"]
)

if option == "Ejercicio 1 - Titanic":
    st.header("🚢 Ejercicio 1: Dataset Titanic")
    uploaded_file = st.file_uploader("Sube el archivo titanic.csv", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.subheader("Datos originales")
        st.write(df.head())
        df = df.drop(columns=["Name", "Ticket", "Cabin"], errors="ignore")

        if "Age" in df.columns:
            df["Age"].fillna(df["Age"].mean(), inplace=True)
        if "Embarked" in df.columns:
            df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)
        if "Fare" in df.columns:
            df["Fare"].fillna(df["Fare"].mean(), inplace=True)

        le = LabelEncoder()
        if "Sex" in df.columns:
            df["Sex"] = le.fit_transform(df["Sex"])
        if "Embarked" in df.columns:
            df["Embarked"] = le.fit_transform(df["Embarked"])

        scaler = StandardScaler()
        for col in ["Age", "Fare"]:
            if col in df.columns:
                df[[col]] = scaler.fit_transform(df[[col]])

        if "Survived" in df.columns:
            X = df.drop("Survived", axis=1)
            y = df["Survived"]
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

            st.subheader("Datos procesados (primeros 5 registros)")
            st.write(df.head())
            st.write("Shape del conjunto de entrenamiento:", X_train.shape)
            st.write("Shape del conjunto de prueba:", X_test.shape)
        else:
            st.warning("⚠️ La columna 'Survived' no se encontró en el dataset.")



elif option == "Ejercicio 2 - Student Performance":
    st.header("🎓 Ejercicio 2: Dataset Student Performance")
    uploaded_file = st.file_uploader("Sube el archivo student-mat.csv", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file, sep=",")  # este dataset usa ';'
        st.subheader("Datos originales")
        st.write(df.head())

        cat_vars = df.select_dtypes(include="object").columns.tolist()
        st.write("Variables categóricas detectadas:", cat_vars)

        df = df.drop_duplicates()

        df = pd.get_dummies(df, drop_first=True)

        scaler = MinMaxScaler()
        num_cols = [c for c in ["age", "absences", "G1", "G2"] if c in df.columns]
        if num_cols:
            df[num_cols] = scaler.fit_transform(df[num_cols])

        if "G3" in df.columns:
            X = df.drop("G3", axis=1)
            y = df["G3"]

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            st.subheader("Datos procesados (primeros 5 registros)")
            st.write(df.head())
            st.write("Shape entrenamiento:", X_train.shape)
            st.write("Shape prueba:", X_test.shape)

            st.subheader("Correlación entre notas G1, G2 y G3")
            try:
                corr = df[["G1", "G2", "G3"]].corr()
                st.write(corr)
            except:
                st.warning("No se encontraron todas las columnas G1, G2, G3.")
        else:
            st.warning("⚠️ La columna 'G3' no se encontró en el dataset.")

elif option == "Ejercicio 3 - Iris":
    st.header("🌸 Ejercicio 3: Dataset Iris")

    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target

    st.subheader("Datos originales")
    st.write(df.head())

    scaler = StandardScaler()
    df[iris.feature_names] = scaler.fit_transform(df[iris.feature_names])

    X = df[iris.feature_names]
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    st.subheader("Datos estandarizados (primeros 5 registros)")
    st.write(df.head())
    st.write("Shape entrenamiento:", X_train.shape)
    st.write("Shape prueba:", X_test.shape)

    st.subheader("Gráfico de dispersión (Sepal length vs Petal length)")
    fig, ax = plt.subplots()
    for i in range(3):
        ax.scatter(
            df[df["target"] == i][iris.feature_names[0]],
            df[df["target"] == i][iris.feature_names[2]],
            label=iris.target_names[i]
        )
    ax.set_xlabel("Sepal length (estandarizado)")
    ax.set_ylabel("Petal length (estandarizado)")
    ax.legend()
    st.pyplot(fig)

    st.subheader("Estadísticas descriptivas del dataset estandarizado")
    st.write(df.describe())
