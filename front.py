
import streamlit as st
import requests

api_url = "http://127.0.0.1:8000/predict"

st.title("EuroSAT Classifier")

st.write("Загрузите изображение для определения класса.")

uploaded_file = st.file_uploader(
    "Выберите изображение",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file is not None:st.image( uploaded_file, caption="Загруженное изображение",width=300)

if st.button("Предсказать"):

    if uploaded_file is None:
        st.warning("Сначала загрузите изображение")

    else:
        files = {
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type
            )
        }

        try:
            response = requests.post(
                api_url,
                files=files,
                timeout=30
            )

            if response.status_code == 200:
                result = response.json()

                st.success(
                    f"Результат: {result['class_name']}"
                )

                st.write(
                    f"ID класса: {result['class_id']}"
                )

            else:
                st.error(
                    f"Ошибка: {response.status_code}"
                )
                st.write(response.text)

        except requests.exceptions.ConnectionError:
            st.error(
                "Ошибка подключения! "
                "Проверьте, запущен ли FastAPI на порту 8000."
            )

        except requests.exceptions.RequestException as e:
            st.error(f"Ошибка запроса: {e}")
