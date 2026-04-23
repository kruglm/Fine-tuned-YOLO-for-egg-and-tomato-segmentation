import io
from pathlib import Path
from typing import Dict, Tuple, List

import cv2
import numpy as np
from PIL import Image
import streamlit as st

from ultralytics import YOLO

from global_const import CLASS_NAMES, CLASS_EMOJIS, CLASS_COLORS_RGB, CONF_THRESHOLD, IOU_THRESHOLD, IMG_SIZE


@st.cache_resource
def load_model(model_path: str) -> YOLO:
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Файл весов не найден: {model_path}")
    return YOLO(str(model_file))


def overlay_mask(
    image_rgb: np.ndarray,
    mask_bool: np.ndarray,
    color_rgb: Tuple[int, int, int],
    alpha: float = 0.40
) -> np.ndarray:
    out = image_rgb.astype(np.float32).copy()
    color = np.array(color_rgb, dtype=np.float32).reshape(1, 1, 3)
    out[mask_bool] = (1 - alpha) * out[mask_bool] + alpha * color[0, 0]
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_box(
    image_rgb: np.ndarray,
    box_xyxy: Tuple[int, int, int, int],
    color_rgb: Tuple[int, int, int],
    thickness: int = 2
) -> np.ndarray:
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
    x1, y1, x2, y2 = box_xyxy
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color_bgr, thickness)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def put_label(
    image_rgb: np.ndarray,
    text: str,
    x: int,
    y: int,
    color_rgb: Tuple[int, int, int]
) -> np.ndarray:
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])

    cv2.putText(
        image_bgr,
        text,
        (x, max(20, y)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color_bgr,
        2,
        cv2.LINE_AA
    )
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def run_inference_and_visualize(
    model: YOLO,
    image_rgb: np.ndarray,
    show_boxes: bool = True,
    show_scores: bool = True,
    show_only_mask: bool = False,
    alpha: float = 0.40
) -> Tuple[np.ndarray, Dict[str, int]]:
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    results = model.predict(
        source=image_bgr,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        imgsz=IMG_SIZE,
        augment=False,
        device="cpu",
        verbose=False
    )

    result = results[0]
    h, w = image_rgb.shape[:2]

    counts = {name: 0 for name in CLASS_NAMES.values()}

    if result.boxes is None or len(result.boxes) == 0:
        if show_only_mask:
            return np.zeros_like(image_rgb), counts
        return image_rgb.copy(), counts

    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy()

    masks_xy: List[np.ndarray] | None = None
    if result.masks is not None and result.masks.xy is not None:
        masks_xy = result.masks.xy

    if show_only_mask:
        vis = np.zeros((h, w, 3), dtype=np.uint8)
    else:
        vis = image_rgb.copy()

    for i, (box, cls_id, conf) in enumerate(zip(boxes_xyxy, classes, confs)):
        class_name = CLASS_NAMES.get(int(cls_id), f"class_{cls_id}")
        counts[class_name] = counts.get(class_name, 0) + 1

        color_rgb = CLASS_COLORS_RGB.get(int(cls_id), (255, 0, 255))

        if masks_xy is not None and i < len(masks_xy):
            poly = np.round(masks_xy[i]).astype(np.int32)
            if len(poly) >= 3:
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask, [poly], 1)
                vis = overlay_mask(vis, mask.astype(bool),
                                   color_rgb, alpha=alpha)

        if show_boxes and not show_only_mask:
            x1, y1, x2, y2 = np.round(box).astype(int)
            vis = draw_box(vis, (x1, y1, x2, y2), color_rgb, thickness=2)

            if show_scores:
                label = f"{class_name}: {conf:.2f}"
                vis = put_label(vis, label, x1, y1 - 5, color_rgb)
            else:
                label = f"{class_name}"
                vis = put_label(vis, label, x1, y1 - 5, color_rgb)

    return vis, counts


def image_to_download_bytes(image_rgb: np.ndarray) -> bytes:
    pil_img = Image.fromarray(image_rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return buf.read()


def display_counts(counts: Dict[str, int]) -> None:
    if not counts or all(v == 0 for v in counts.values()):
        st.info("🔍 Объекты не обнаружены")
        return

    total = sum(counts.values())

    st.markdown(f"### 📊 Найдено объектов: **{total}**")
    st.markdown("---")

    cols = st.columns(len(counts))

    for idx, (class_name, count) in enumerate(counts.items()):
        with cols[idx]:
            emoji = "❓"
            for cls_id, name in CLASS_NAMES.items():
                if name == class_name:
                    emoji = CLASS_EMOJIS.get(cls_id, "❓")
                    break

            if count > 0:
                st.markdown(
                    f"""
                    <div style="
                        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                        border-radius: 12px;
                        padding: 16px;
                        text-align: center;
                        color: white;
                        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                    ">
                        <div style="font-size: 32px; margin-bottom: 8px;">{emoji}</div>
                        <div style="font-size: 14px; opacity: 0.9; margin-bottom: 4px;">{class_name}</div>
                        <div style="font-size: 28px; font-weight: bold;">{count}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"""
                    <div style="
                        background: #f0f0f0;
                        border-radius: 12px;
                        padding: 16px;
                        text-align: center;
                        color: #666;
                        opacity: 0.6;
                    ">
                        <div style="font-size: 32px; margin-bottom: 8px;">{emoji}</div>
                        <div style="font-size: 14px; margin-bottom: 4px;">{class_name}</div>
                        <div style="font-size: 28px; font-weight: bold;">{count}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.markdown("#### 📈 Распределение")
    for class_name, count in counts.items():
        if count > 0:
            percentage = (count / total) * 100
            emoji = "❓"
            for cls_id, name in CLASS_NAMES.items():
                if name == class_name:
                    emoji = CLASS_EMOJIS.get(cls_id, "❓")
                    break
            st.markdown(
                f"{emoji} **{class_name}**: {count} ({percentage:.1f}%)\n"
                f'<progress value="{percentage}" max="100" style="width:100%; height:20px"></progress>',
                unsafe_allow_html=True
            )
