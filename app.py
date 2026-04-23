from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from global_const import CLASS_NAMES, MODEL_PATH, IMG_SIZE
from inference import load_model, run_inference_and_visualize, display_counts, image_to_download_bytes


st.set_page_config(page_title="YOLO Segmentation Demo", layout="wide")
st.title("🔍 Сегментация перепелиных яиц и помидоров черри")
st.write("Загрузи изображение, и приложение построит маски объектов с помощью обученной YOLO.")


# MODEL LOAD
try:
    model = load_model(MODEL_PATH)
    st.success("✅ Модель успешно загружена")
except Exception as e:
    st.error(f"❌ Не удалось загрузить модель: {e}")
    st.stop()


# SIDEBAR
st.sidebar.header("⚙️ Параметры отображения")


show_boxes = st.sidebar.checkbox("🔲 Показывать bounding box", value=True)
show_scores = st.sidebar.checkbox("🏷️ Показывать confidence score", value=True)
show_only_mask = st.sidebar.checkbox("🎭 Только маска (без фона)", value=False)
mask_alpha = st.sidebar.slider("🎨 Прозрачность маски", 0.1, 0.9, 0.4, 0.05)


if show_only_mask:
    show_boxes = False
    show_scores = False


with st.sidebar.expander("ℹ️ О модели"):
    st.markdown(f"""
    - **Путь к весам**: `{MODEL_PATH}`
    - **Классы**: {len(CLASS_NAMES)}
    - **Размер входа**: {IMG_SIZE}×{IMG_SIZE}
    """)


# FILE UPLOAD
uploaded_file = st.file_uploader(
    "📤 Загрузите изображение",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
    help="Поддерживаемые форматы: JPG, JPEG, PNG, BMP, WEBP"
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_rgb = np.array(image)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🖼️ Исходное изображение")
        st.image(image_rgb, use_container_width=True)

    with st.spinner("🔄 Выполняется сегментация..."):
        result_rgb, counts = run_inference_and_visualize(
            model=model,
            image_rgb=image_rgb,
            show_boxes=show_boxes,
            show_scores=show_scores,
            show_only_mask=show_only_mask,
            alpha=mask_alpha
        )

    with col2:
        st.subheader("✨ Результат")
        st.image(result_rgb, use_container_width=True)

    st.markdown("## 📋 Статистика обнаружения")
    display_counts(counts)

    result_bytes = image_to_download_bytes(result_rgb)
    original_stem = Path(uploaded_file.name).stem

    st.download_button(
        label="💾 Скачать результат",
        data=result_bytes,
        file_name=f"{original_stem}_segmented.png",
        mime="image/png",
        type="primary"
    )
else:
    st.info("👆 Выберите изображение для начала работы")

    with st.expander("💡 Как использовать"):
        st.markdown("""
        1. Нажмите **«Выберите файл»** или перетащите изображение в область загрузки
        2. Дождитесь завершения обработки
        3. Настройте отображение в панели слева:
           - 🔲 Включить/выключить bounding boxes
           - 🏷️ Показать/скрыть confidence scores
           - 🎭 Режим только маски
           - 🎨 Настроить прозрачность
        4. Скачайте результат кнопкой **«💾 Скачать результат»**
        """)
