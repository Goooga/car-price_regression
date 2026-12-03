import pickle

import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Прогноз стоимости автомобиля",
    page_icon="🚗",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    with open("car_price_model.pickle", "rb") as file:
        return pickle.load(file)


@st.cache_data
def load_data():
    url = (
        "https://raw.githubusercontent.com/Murcha1990/"
        "MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
    )
    return pd.read_csv(url)


def prepare_new_cars(cars, artifacts):
    """Подготовка исходных признаков для модели."""
    data = cars.copy().drop(columns="selling_price", errors="ignore")

    required_columns = [
        "name", "year", "km_driven", "fuel", "seller_type",
        "transmission", "owner", "mileage", "engine",
        "max_power", "torque", "seats",
    ]

    missing_columns = [
        col for col in required_columns if col not in data.columns
    ]
    if missing_columns:
        raise ValueError(
            "В данных не хватает столбцов: " + ", ".join(missing_columns)
        )

    for col in ["mileage", "engine", "max_power"]:
        data[col] = (
            data[col]
            .astype("string")
            .str.extract(r"(\d+(?:\.\d+)?)", expand=False)
            .astype(float)
        )

    pattern = (
        r"(?i)^\s*(\d+(?:\.\d+)?)\s*(nm|kgm)\s*"
        r"(?:@|at)\s*(\d+)(?:\s*-\s*(\d+))?\s*rpm"
    )

    parts = data["torque"].astype("string").str.extract(pattern)
    parts.columns = ["value", "unit", "rpm_start", "rpm_end"]

    value = pd.to_numeric(parts["value"], errors="coerce")
    rpm_start = pd.to_numeric(parts["rpm_start"], errors="coerce").astype(float)
    rpm_end = pd.to_numeric(parts["rpm_end"], errors="coerce").astype(float)

    data["torque"] = value * parts["unit"].str.lower().map({
        "nm": 1,
        "kgm": 9.80665,
    })

    data["max_torque_rpm"] = rpm_start.where(
        rpm_end.isna(),
        (rpm_start + rpm_end) / 2,
    )

    for col, median in artifacts["numeric_medians"].items():
        if col in data.columns:
            data[col] = data[col].fillna(median)

    data[["engine", "seats"]] = data[["engine", "seats"]].astype(int)
    data["name"] = data["name"].astype("string").str.split().str[0]
    data["seats"] = data["seats"].astype("string")

    data["year_squared"] = (
        data["year"] - artifacts["year_center"]
    ) ** 2

    data["power_per_liter"] = (
        data["max_power"] / (data["engine"] / 1000).where(data["engine"] != 0)
    )

    new_features = ["year_squared", "power_per_liter"]
    data[new_features] = data[new_features].fillna(
        artifacts["new_feature_medians"]
    )

    cat_cols = data.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    data = pd.get_dummies(data, columns=cat_cols, dtype=int)
    data = data.reindex(
        columns=artifacts["feature_columns"],
        fill_value=0,
    )

    return artifacts["scaler"].transform(data)


def predict_prices(cars, artifacts):
    prepared_data = prepare_new_cars(cars, artifacts)
    return artifacts["model"].predict(prepared_data)


artifacts = load_artifacts()

st.title("🚗 Прогноз стоимости автомобиля")
st.write(
    "Приложение использует модель Ridge, обученную на данных "
    "о продаже автомобилей."
)

tab_predict, tab_eda, tab_coefficients = st.tabs([
    "Прогноз",
    "Исследование данных",
    "Коэффициенты модели",
])


with tab_predict:
    st.subheader("Прогноз стоимости")
    mode = st.radio(
        "Как передать данные?",
        ["Заполнить данные автомобиля", "Загрузить CSV"],
    )

    if mode == "Заполнить данные автомобиля":
        with st.form("car_form"):
            col1, col2 = st.columns(2)

            with col1:
                name = st.text_input(
                    "Название автомобиля",
                    value="Maruti Swift",
                )
                year = st.number_input(
                    "Год выпуска", min_value=1950, max_value=2030, value=2015
                )
                km_driven = st.number_input(
                    "Пробег, км", min_value=0, value=50000, step=1000
                )
                fuel = st.selectbox(
                    "Топливо", ["Petrol", "Diesel", "CNG", "LPG"]
                )
                seller_type = st.selectbox(
                    "Продавец", ["Individual", "Dealer", "Trustmark Dealer"]
                )
                transmission = st.selectbox(
                    "Коробка передач", ["Manual", "Automatic"]
                )

            with col2:
                owner = st.selectbox(
                    "Владелец",
                    [
                        "First Owner",
                        "Second Owner",
                        "Third Owner",
                        "Fourth & Above Owner",
                        "Test Drive Car",
                    ],
                )
                mileage = st.text_input(
                    "Расход / пробег на единицу топлива", value="18.0 kmpl"
                )
                engine = st.text_input("Объём двигателя", value="1200 CC")
                max_power = st.text_input(
                    "Максимальная мощность", value="80 bhp"
                )
                torque = st.text_input(
                    "Крутящий момент", value="110 Nm at 4000 rpm"
                )
                seats = st.number_input(
                    "Количество мест", min_value=1, max_value=14, value=5
                )

            submitted = st.form_submit_button("Рассчитать стоимость")

        if submitted:
            car = pd.DataFrame([{
                "name": name,
                "year": year,
                "km_driven": km_driven,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                "torque": torque,
                "seats": seats,
            }])

            try:
                prediction = predict_prices(car, artifacts)[0]
                st.metric("Прогноз стоимости", f"{prediction:,.0f}")
                if prediction < 0:
                    st.warning(
                        "Модель предсказала отрицательную цену. "
                        "Это ограничение линейной модели."
                    )
            except (ValueError, TypeError, KeyError) as error:
                st.error(f"Не удалось обработать данные: {error}")

    else:
        st.write(
            "Загрузите CSV с теми же столбцами, что и в исходном наборе данных."
        )
        uploaded_file = st.file_uploader("CSV-файл", type="csv")

        if uploaded_file is not None:
            try:
                cars = pd.read_csv(uploaded_file)

                if cars.empty:
                    st.warning("Файл не содержит строк с автомобилями.")
                else:
                    results = cars.copy()
                    results["predicted_price"] = predict_prices(cars, artifacts)

                    st.dataframe(results, use_container_width=True)

                    if (results["predicted_price"] < 0).any():
                        st.warning(
                            "Для некоторых автомобилей модель предсказала "
                            "отрицательную цену."
                        )

                    st.download_button(
                        "Скачать прогнозы",
                        data=results.to_csv(index=False).encode("utf-8"),
                        file_name="car_price_predictions.csv",
                        mime="text/csv",
                    )

            except (ValueError, TypeError, KeyError) as error:
                st.error(f"Не удалось обработать файл: {error}")


with tab_eda:
    st.subheader("Исследование обучающих данных")

    try:
        data = load_data()

        st.write("Первые строки исходного набора данных:")
        st.dataframe(data.head(), use_container_width=True)

        st.write("Количество автомобилей по году выпуска:")
        year_counts = data["year"].value_counts().sort_index()
        st.bar_chart(year_counts)

        st.write("Количество автомобилей по типу топлива:")
        fuel_counts = data["fuel"].value_counts()
        st.bar_chart(fuel_counts)

        st.write("Основные статистики цены:")
        st.dataframe(
            data[["selling_price"]].describe(),
            use_container_width=True,
        )

    except Exception as error:
        st.error(f"Не удалось загрузить данные для графиков: {error}")


with tab_coefficients:
    st.subheader("Коэффициенты модели Ridge")
    st.write(
        "Признаки перед обучением масштабировались. "
        "Показаны 20 коэффициентов с наибольшим абсолютным значением."
    )

    coefficients = pd.DataFrame({
        "Признак": artifacts["feature_columns"],
        "Коэффициент": np.asarray(artifacts["model"].coef_).ravel(),
    })

    coefficients["Абсолютное значение"] = (
        coefficients["Коэффициент"].abs()
    )

    coefficients = coefficients.sort_values(
        "Абсолютное значение", ascending=False
    ).head(20)

    st.dataframe(coefficients, use_container_width=True)
    st.bar_chart(coefficients.set_index("Признак")["Коэффициент"])
