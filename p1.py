import cv2
import mediapipe as mp
import numpy as np
import time
import math

# ---------------- FAST Camera (Windows) ----------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 60)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# ---------------- FAST MediaPipe ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ---------------- Window ----------------
WIN = "Gesture Paints"
cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# ---------------- UI ----------------
PAD = 10
SW = 34
GAP = 8
PANEL_W = PAD * 2 + SW

bg_swatches = [
    {"name": "WHITE_BG", "mode": "WHITE", "bgr": (255, 255, 255)},
    {"name": "BLACK_BG", "mode": "BLACK", "bgr": (0, 0, 0)},
]

color_swatches = [
    {"name": "PURPLE", "bgr": (255, 0, 255)},
    {"name": "BLUE",   "bgr": (255, 0, 0)},
    {"name": "GREEN",  "bgr": (0, 255, 0)},
    {"name": "YELLOW", "bgr": (0, 255, 255)},
    {"name": "WHITE",  "bgr": (255, 255, 255)},
    {"name": "ERASER", "bgr": None},  # eraser paints background color
]

sizes = [4, 8, 14, 22]
size_names = ["S", "M", "L", "XL"]

# ---------------- State ----------------
background_mode = "BLACK"
current_color = (255, 0, 255)
current_size = 8

draw_layer = None

# ---------------- Speed + stability ----------------
smooth_factor = 0.65
max_step = 5
prev_draw = None
smooth_pt = None
velocity = (0.0, 0.0)
last_pt_time = None

last_seen_time = 0.0
hold_seconds = 0.25

tap_cooldown = 0.20
last_tap_time = 0.0

SCALE = 0.60  # only for faster processing (NOT for x,y calculation)

def fingers_state(hand):
    index_up = hand.landmark[8].y < hand.landmark[6].y
    middle_up = hand.landmark[12].y < hand.landmark[10].y
    return index_up, middle_up

def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v

def inside(x, y, rect):
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2

def interpolate_line(img, p1, p2, col, thickness, step=max_step):
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    dist = int(math.hypot(dx, dy))
    steps = max(1, dist // step)
    px, py = x1, y1
    for i in range(1, steps + 1):
        ix = int(x1 + dx * i / steps)
        iy = int(y1 + dy * i / steps)
        cv2.line(img, (px, py), (ix, iy), col, thickness)
        px, py = ix, iy

def bg_color():
    return (255, 255, 255) if background_mode == "WHITE" else (0, 0, 0)

def draw_ui(frame):
    rects = {}
    x = PAD
    y = PAD

    # BG swatches
    for s in bg_swatches:
        r = (x, y, x + SW, y + SW)
        rects[s["name"]] = r
        cv2.rectangle(frame, (r[0], r[1]), (r[2], r[3]), s["bgr"], -1)
        active = (background_mode == s["mode"])
        cv2.rectangle(frame, (r[0], r[1]), (r[2], r[3]),
                      (0, 255, 0) if active else (200, 200, 200), 2)
        y += SW + GAP

    y += 8

    # Colors
    for c in color_swatches:
        r = (x, y, x + SW, y + SW)
        rects[c["name"]] = r
        fill = c["bgr"] if c["bgr"] is not None else (80, 80, 80)
        cv2.rectangle(frame, (r[0], r[1]), (r[2], r[3]), fill, -1)
        if c["name"] == "ERASER":
            cv2.putText(frame, "E", (r[0] + 10, r[1] + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        active = (current_color == c["bgr"]) if c["bgr"] is not None else (current_color is None)
        cv2.rectangle(frame, (r[0], r[1]), (r[2], r[3]),
                      (0, 255, 0) if active else (200, 200, 200), 2)
        y += SW + GAP

    y += 8

    # Sizes
    for i, s in enumerate(sizes):
        r = (x, y, x + SW, y + SW)
        rects[f"SIZE_{s}"] = r
        cx, cy = (r[0] + SW // 2, r[1] + SW // 2)
        cv2.circle(frame, (cx, cy), max(2, s // 2), (255, 255, 255), -1)
        cv2.circle(frame, (cx, cy), max(2, s // 2), (0, 0, 0), 1)
        cv2.rectangle(frame, (r[0], r[1]), (r[2], r[3]),
                      (0, 255, 0) if current_size == s else (200, 200, 200),
                      2 if current_size == s else 1)
        cv2.putText(frame, size_names[i], (r[2] + 6, r[1] + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y += SW + GAP

    return rects

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    H, W, _ = frame.shape

    if draw_layer is None:
        draw_layer = np.zeros((H, W, 3), dtype=np.uint8)

    out = np.full((H, W, 3), bg_color(), dtype=np.uint8)
    ui_frame = frame.copy()
    rects = draw_ui(ui_frame)

    # FAST mediapipe on smaller frame
    small = cv2.resize(frame, (0, 0), fx=SCALE, fy=SCALE)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    now = time.time()
    mode_text = "NONE"

    got_hand = False
    if results.multi_hand_landmarks:
        got_hand = True
        hand = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(ui_frame, hand, mp_hands.HAND_CONNECTIONS)

        index_up, middle_up = fingers_state(hand)

        # ✅ FIXED: correct coordinates (NO scale math)
        x = int(hand.landmark[8].x * W)
        y = int(hand.landmark[8].y * H)

        last_seen_time = now

        if index_up and middle_up:
            mode_text = "TAP"
            prev_draw = None
            smooth_pt = None
            velocity = (0.0, 0.0)
            last_pt_time = None
            cv2.circle(ui_frame, (x, y), 10, (0, 255, 0), -1)

            if (now - last_tap_time) > tap_cooldown:
                if inside(x, y, rects["BLACK_BG"]):
                    background_mode = "BLACK"
                    last_tap_time = now
                elif inside(x, y, rects["WHITE_BG"]):
                    background_mode = "WHITE"
                    last_tap_time = now

                for c in color_swatches:
                    if inside(x, y, rects[c["name"]]):
                        current_color = c["bgr"]
                        last_tap_time = now
                        break

                for s in sizes:
                    if inside(x, y, rects[f"SIZE_{s}"]):
                        current_size = s
                        last_tap_time = now
                        break

        elif index_up and not middle_up:
            mode_text = "DRAW"

            if smooth_pt is None:
                smooth_pt = (x, y)
                velocity = (0.0, 0.0)
                last_pt_time = now
            else:
                sx, sy = smooth_pt
                nsx = int(smooth_factor * sx + (1 - smooth_factor) * x)
                nsy = int(smooth_factor * sy + (1 - smooth_factor) * y)
                dt = max(1e-3, now - (last_pt_time if last_pt_time else now))
                vx = (nsx - sx) / dt
                vy = (nsy - sy) / dt
                velocity = (0.6 * velocity[0] + 0.4 * vx, 0.6 * velocity[1] + 0.4 * vy)
                smooth_pt = (nsx, nsy)
                last_pt_time = now

            sx, sy = smooth_pt
            cv2.circle(ui_frame, (sx, sy), 8, (255, 255, 255), 2)

            if not (sx <= PANEL_W and sy <= 420):
                draw_col = bg_color() if current_color is None else current_color
                if prev_draw is None:
                    prev_draw = (sx, sy)
                else:
                    interpolate_line(draw_layer, prev_draw, (sx, sy), draw_col, current_size)
                    prev_draw = (sx, sy)
        else:
            prev_draw = None
            smooth_pt = None
            velocity = (0.0, 0.0)
            last_pt_time = None

    if not got_hand:
        if prev_draw is not None and smooth_pt is not None and (now - last_seen_time) <= hold_seconds:
            mode_text = "DRAW (HOLD)"
            sx, sy = smooth_pt
            dt = max(1e-3, now - (last_pt_time if last_pt_time else now))
            px = int(sx + velocity[0] * dt)
            py = int(sy + velocity[1] * dt)
            px = clamp(px, 0, W - 1)
            py = clamp(py, 0, H - 1)

            if not (px <= PANEL_W and py <= 420):
                draw_col = bg_color() if current_color is None else current_color
                interpolate_line(draw_layer, prev_draw, (px, py), draw_col, current_size)
                prev_draw = (px, py)

            smooth_pt = (px, py)
            last_pt_time = now
        else:
            prev_draw = None
            smooth_pt = None
            velocity = (0.0, 0.0)
            last_pt_time = None

    # compose strokes onto background
    stroke_gray = cv2.cvtColor(draw_layer, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(stroke_gray, 1, 255, cv2.THRESH_BINARY)
    mask_inv = cv2.bitwise_not(mask)

    out = cv2.bitwise_and(out, out, mask=mask_inv)
    out = cv2.bitwise_or(out, draw_layer, mask=mask)

    out = cv2.addWeighted(out, 0.92, ui_frame, 0.08, 0)

    cv2.putText(out, f"Mode: {mode_text}", (PANEL_W + 20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

    cv2.imshow(WIN, out)

    k = cv2.waitKey(1) & 0xFF
    if k == ord('c'):
        draw_layer[:] = 0
        prev_draw = None
        smooth_pt = None
    if k == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
