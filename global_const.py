from typing import Dict, Tuple

MODEL_PATH = "./best.pt"  

CLASS_NAMES: Dict[int, str] = {
    0: "egg",
    1: "red_tomato",
    2: "orange_tomato",
}

CLASS_COLORS_RGB: Dict[int, Tuple[int, int, int]] = {
    0: (255, 255, 255),   # egg
    1: (255, 0, 0),       # red tomato
    2: (255, 165, 0),     # orange tomato
}


CLASS_EMOJIS: Dict[int, str] = {
    0: "🥚",   # egg
    1: "🍅",   # red tomato
    2: "🍊",   # orange tomato
}


CONF_THRESHOLD = 0.2
IOU_THRESHOLD = 0.45
IMG_SIZE = 640