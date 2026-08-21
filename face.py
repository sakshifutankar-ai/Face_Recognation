"""
face_emotion_app.py
--------------------
Face Expression & Mood Analyzer - single-file version.

Built ONLY with: OpenCV (camera + drawing), MediaPipe (Face Mesh landmark
detection), Pillow (emoji rendering + Tk image conversion), Tkinter (GUI).

WHAT IT DOES
  1. Detects facial expression live from the webcam.
  2. Shows mood as live percentages (Happy / Sad / Angry / Surprised /
     Excited / Neutral) using a geometric, softmax-based heuristic.
  3. Detects how many faces are in frame and whether each eye is open
     or closed (Eye Aspect Ratio).
  4. Draws a matching cartoon emoji for the dominant reaction.

HOW EMOTIONS ARE ESTIMATED
  MediaPipe/OpenCV don't include a trained emotion classifier, so this
  computes geometric ratios from the 468 face landmarks every frame:
    - EAR (Eye Aspect Ratio)      -> eyes open/closed
    - MAR (Mouth Aspect Ratio)    -> mouth openness
    - Mouth-corner lift           -> smile / frown
    - Eyebrow-to-eye distance     -> raised brows (surprise/excitement)
    - Inner-eyebrow distance      -> furrowed brows (anger)
  These combine into per-emotion scores -> softmax -> clean percentages.
  It's a transparent, tunable heuristic (see the sliders in the app),
  not a deep-learning model, so accuracy depends on lighting/angle.

INSTALL & RUN
    pip install opencv-python mediapipe pillow numpy
    python face_emotion_app.py

  Linux users may also need: sudo apt install python3-tk
"""

import math
import time
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageDraw, ImageTk


# ======================================================================
# THEME  (colors / fonts / layout constants)
# ======================================================================
BG_MAIN = "#12141c"
BG_PANEL = "#1b1e29"
BG_CARD = "#232735"
BG_CARD_HOVER = "#2a2f40"
BORDER = "#2f3444"

ACCENT = "#00d4aa"
ACCENT_DIM = "#0f8f74"
DANGER = "#ff5470"
WARNING = "#ffb454"

TEXT_PRIMARY = "#f2f4f8"
TEXT_SECONDARY = "#9aa1b1"
TEXT_MUTED = "#5c6274"

EMOTION_COLORS = {
    "Happy": "#ffd166",
    "Sad": "#4d96ff",
    "Angry": "#ff5470",
    "Surprised": "#c77dff",
    "Excited": "#ff9f1c",
    "Neutral": "#8d99ae",
}

FONT_FAMILY = "Segoe UI"
FONT_TITLE = (FONT_FAMILY, 20, "bold")
FONT_SUBTITLE = (FONT_FAMILY, 10)
FONT_SECTION = (FONT_FAMILY, 12, "bold")
FONT_BODY = (FONT_FAMILY, 10)
FONT_BODY_BOLD = (FONT_FAMILY, 10, "bold")
FONT_BIG_NUMBER = (FONT_FAMILY, 28, "bold")
FONT_SMALL = (FONT_FAMILY, 9)
FONT_MONO = ("Consolas", 9)

PAD = 12
SIDE_PANEL_WIDTH = 380

EMOTIONS = ["Happy", "Sad", "Angry", "Surprised", "Excited", "Neutral"]


# ======================================================================
# EMOJI RENDERER  (draws cartoon faces with Pillow, no external assets)
# ======================================================================
_EMOJI_CACHE = {}
DARK = (30, 30, 40, 255)
WHITE = (255, 255, 255, 255)


def get_emoji_image(emotion: str, size: int = 140):
    key = (emotion, size)
    if key in _EMOJI_CACHE:
        return _EMOJI_CACHE[key]

    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    face_color = EMOTION_COLORS.get(emotion, "#8d99ae")
    pad = int(size * 0.06)
    draw.ellipse([pad, pad, size - pad, size - pad], fill=face_color)

    lx, rx = size * 0.34, size * 0.66
    eye_y = size * 0.42

    if emotion == "Happy":
        _closed_curve_eyes(draw, lx, rx, eye_y, size * 0.09)
        _mouth_arc(draw, size, smile=True)
    elif emotion == "Excited":
        _round_eyes(draw, lx, rx, eye_y, size * 0.075)
        _raised_brows(draw, lx, rx, eye_y, size * 0.10)
        _open_mouth(draw, size, wide=True)
    elif emotion == "Sad":
        _round_eyes(draw, lx, rx, eye_y, size * 0.055)
        _worried_brows(draw, lx, rx, eye_y, size * 0.10)
        _mouth_arc(draw, size, smile=False)
        _tear(draw, size)
    elif emotion == "Angry":
        _narrow_eyes(draw, lx, rx, eye_y, size * 0.07)
        _angry_brows(draw, lx, rx, eye_y, size * 0.10)
        _grit_mouth(draw, size)
    elif emotion == "Surprised":
        _round_eyes(draw, lx, rx, eye_y, size * 0.075, wide=True)
        _raised_brows(draw, lx, rx, eye_y, size * 0.12)
        _open_mouth(draw, size, wide=False, round_o=True)
    else:  # Neutral
        _round_eyes(draw, lx, rx, eye_y, size * 0.055)
        _flat_mouth(draw, size)

    _EMOJI_CACHE[key] = img
    return img


def _round_eyes(draw, lx, rx, y, r, wide=False):
    rr = r * (1.35 if wide else 1.0)
    for cx in (lx, rx):
        draw.ellipse([cx - rr, y - rr, cx + rr, y + rr], fill=WHITE)
        pr = rr * 0.55
        draw.ellipse([cx - pr, y - pr, cx + pr, y + pr], fill=DARK)


def _closed_curve_eyes(draw, lx, rx, y, r):
    for cx in (lx, rx):
        draw.arc([cx - r, y - r, cx + r, y + r], start=200, end=340, fill=DARK, width=4)


def _narrow_eyes(draw, lx, rx, y, r):
    for cx in (lx, rx):
        draw.ellipse([cx - r, y - r * 0.35, cx + r, y + r * 0.35], fill=DARK)


def _raised_brows(draw, lx, rx, y, r):
    top = y - r * 2.0
    draw.arc([lx - r, top - r * 0.6, lx + r, top + r * 0.6], start=200, end=340, fill=DARK, width=4)
    draw.arc([rx - r, top - r * 0.6, rx + r, top + r * 0.6], start=200, end=340, fill=DARK, width=4)


def _worried_brows(draw, lx, rx, y, r):
    top = y - r * 1.7
    draw.line([lx - r * 1.3, top + r * 0.5, lx + r * 0.8, top - r * 0.4], fill=DARK, width=4)
    draw.line([rx + r * 1.3, top + r * 0.5, rx - r * 0.8, top - r * 0.4], fill=DARK, width=4)


def _angry_brows(draw, lx, rx, y, r):
    top = y - r * 1.7
    draw.line([lx - r * 1.3, top - r * 0.5, lx + r * 0.8, top + r * 0.5], fill=DARK, width=5)
    draw.line([rx + r * 1.3, top - r * 0.5, rx - r * 0.8, top + r * 0.5], fill=DARK, width=5)


def _mouth_arc(draw, size, smile=True):
    cx, cy = size * 0.5, size * 0.62
    w, h = size * 0.17, size * 0.10
    bbox = [cx - w, cy - h, cx + w, cy + h]
    if smile:
        draw.arc(bbox, start=20, end=160, fill=DARK, width=5)
    else:
        draw.arc(bbox, start=200, end=340, fill=DARK, width=5)


def _flat_mouth(draw, size):
    cx, cy = size * 0.5, size * 0.63
    w = size * 0.15
    draw.line([cx - w, cy, cx + w, cy], fill=DARK, width=5)


def _grit_mouth(draw, size):
    cx, cy = size * 0.5, size * 0.64
    w, h = size * 0.19, size * 0.035
    draw.rectangle([cx - w, cy - h, cx + w, cy + h], fill=DARK)


def _open_mouth(draw, size, wide=False, round_o=False):
    cx, cy = size * 0.5, size * 0.63
    if round_o:
        r = size * 0.075
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=DARK)
        draw.ellipse([cx - r * 0.55, cy - r * 0.55, cx + r * 0.55, cy + r * 0.4], fill=(200, 70, 70, 255))
    else:
        w = size * (0.22 if wide else 0.16)
        h = size * 0.13
        draw.pieslice([cx - w, cy - h, cx + w, cy + h], start=20, end=160, fill=DARK)
        draw.rectangle([cx - w * 0.5, cy - h * 0.15, cx + w * 0.5, cy + h * 0.05], fill=WHITE)


def _tear(draw, size):
    x, y = size * 0.68, size * 0.48
    draw.polygon(
        [(x, y), (x - size * 0.035, y + size * 0.09), (x + size * 0.035, y + size * 0.09)],
        fill=(77, 150, 255, 255),
    )
    draw.ellipse(
        [x - size * 0.035, y + size * 0.06, x + size * 0.035, y + size * 0.13],
        fill=(77, 150, 255, 255),
    )


# ======================================================================
# EMOTION ENGINE  (MediaPipe landmark geometry -> heuristic classifier)
# ======================================================================
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

MOUTH_LEFT, MOUTH_RIGHT = 61, 291
MOUTH_TOP, MOUTH_BOTTOM = 13, 14

LEFT_BROW_INNER, RIGHT_BROW_INNER = 55, 285
LEFT_BROW_MID, RIGHT_BROW_MID = 105, 334
LEFT_EYE_TOP, RIGHT_EYE_TOP = 159, 386

FACE_TOP, CHIN = 10, 152
FACE_LEFT, FACE_RIGHT = 234, 454


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _softmax(values, temperature=0.45):
    arr = np.array(values, dtype=np.float64) / max(temperature, 1e-6)
    arr -= arr.max()
    exp = np.exp(arr)
    return exp / exp.sum()


class FaceResult:
    def __init__(self):
        self.bbox = (0, 0, 0, 0)
        self.landmarks_px = []
        self.left_ear = 0.0
        self.right_ear = 0.0
        self.left_eye_open = True
        self.right_eye_open = True
        self.mood_scores = {}
        self.dominant_emotion = "Neutral"


class EmotionEngine:
    def __init__(self, max_faces=4, detection_conf=0.5, tracking_conf=0.5):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_faces,
            refine_landmarks=True,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )
        self.ear_threshold = 0.21
        self.smile_sensitivity = 1.0
        self.brow_sensitivity = 1.0

    def close(self):
        self.face_mesh.close()

    def process(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        rgb = frame_bgr[:, :, ::-1]
        results = self.face_mesh.process(rgb)

        faces = []
        if not results.multi_face_landmarks:
            return faces

        for face_landmarks in results.multi_face_landmarks:
            pts = [(lm.x * w, lm.y * h) for lm in face_landmarks.landmark]
            faces.append(self._analyze_face(pts, w, h))
        return faces

    def _analyze_face(self, pts, frame_w, frame_h):
        fr = FaceResult()
        fr.landmarks_px = pts

        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x_min, x_max = max(min(xs), 0), min(max(xs), frame_w)
        y_min, y_max = max(min(ys), 0), min(max(ys), frame_h)
        fr.bbox = (int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min))

        face_w = _dist(pts[FACE_LEFT], pts[FACE_RIGHT]) + 1e-6
        face_h = _dist(pts[FACE_TOP], pts[CHIN]) + 1e-6

        left_ear = self._compute_ear(pts, LEFT_EYE_IDX)
        right_ear = self._compute_ear(pts, RIGHT_EYE_IDX)
        fr.left_ear, fr.right_ear = left_ear, right_ear
        fr.left_eye_open = left_ear >= self.ear_threshold
        fr.right_eye_open = right_ear >= self.ear_threshold

        mouth_w = _dist(pts[MOUTH_LEFT], pts[MOUTH_RIGHT]) + 1e-6
        mouth_h = _dist(pts[MOUTH_TOP], pts[MOUTH_BOTTOM])
        mar = mouth_h / mouth_w

        mouth_center_y = (pts[MOUTH_TOP][1] + pts[MOUTH_BOTTOM][1]) / 2
        corner_avg_y = (pts[MOUTH_LEFT][1] + pts[MOUTH_RIGHT][1]) / 2
        corner_lift = (mouth_center_y - corner_avg_y) / face_h

        brow_eye_l = _dist(pts[LEFT_BROW_MID], pts[LEFT_EYE_TOP])
        brow_eye_r = _dist(pts[RIGHT_BROW_MID], pts[RIGHT_EYE_TOP])
        brow_raise = ((brow_eye_l + brow_eye_r) / 2) / face_h

        inner_brow_dist = _dist(pts[LEFT_BROW_INNER], pts[RIGHT_BROW_INNER]) / face_w

        fr.mood_scores, fr.dominant_emotion = self._classify_emotion(
            corner_lift, mar, brow_raise, inner_brow_dist
        )
        return fr

    def _compute_ear(self, pts, idx6):
        p1, p2, p3, p4, p5, p6 = [pts[i] for i in idx6]
        vertical = _dist(p2, p6) + _dist(p3, p5)
        horizontal = 2.0 * _dist(p1, p4)
        return vertical / (horizontal + 1e-6)

    def _classify_emotion(self, corner_lift, mar, brow_raise, inner_brow_dist):
        s = self.smile_sensitivity
        b = self.brow_sensitivity

        happy_raw = max(0.0, corner_lift) * s * 18.0
        sad_raw = max(0.0, -corner_lift) * s * 18.0
        brow_up_signal = max(0.0, brow_raise - 0.30) * b * 12.0
        mouth_open_signal = max(0.0, mar - 0.32) * 6.0
        surprised_raw = brow_up_signal * 1.3 + mouth_open_signal
        angry_raw = max(0.0, 0.24 - inner_brow_dist) * b * 16.0
        # Starts slightly below Happy so a calm smile alone reads as Happy;
        # only tips over into Excited once brows raise and/or mouth opens.
        excited_raw = happy_raw * 0.8 + happy_raw * brow_up_signal * 1.4 + mouth_open_signal * 0.7
        neutral_raw = 0.6

        raw = {
            "Happy": happy_raw,
            "Sad": sad_raw,
            "Angry": angry_raw,
            "Surprised": surprised_raw,
            "Excited": excited_raw,
            "Neutral": neutral_raw,
        }

        probs = _softmax(list(raw.values()), temperature=0.45)
        scores = {emo: round(float(p) * 100, 1) for emo, p in zip(raw.keys(), probs)}
        dominant = max(scores, key=scores.get)
        return scores, dominant


# ======================================================================
# GUI APP  (Tkinter dashboard)
# ======================================================================
class FaceEmotionApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Face Expression & Mood Analyzer")
        self.root.geometry("1280x760")
        self.root.minsize(1100, 680)
        self.root.configure(bg=BG_MAIN)

        self.engine = EmotionEngine(max_faces=4)
        self.cap = None
        self.running = False
        self.show_landmarks = tk.BooleanVar(value=True)
        self.mirror_feed = tk.BooleanVar(value=True)

        self._last_frame_time = time.time()
        self._fps = 0.0
        self._last_emoji_key = None
        self._emoji_tk_img = None

        self._setup_style()
        self._build_layout()

    # ------------------------------------------------------------------
    def _setup_style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TFrame", background=BG_MAIN)
        style.configure("Panel.TFrame", background=BG_PANEL)
        style.configure("Card.TFrame", background=BG_CARD)

        style.configure("TLabel", background=BG_MAIN, foreground=TEXT_PRIMARY, font=FONT_BODY)
        style.configure("Panel.TLabel", background=BG_PANEL, foreground=TEXT_PRIMARY, font=FONT_BODY)
        style.configure("Card.TLabel", background=BG_CARD, foreground=TEXT_PRIMARY, font=FONT_BODY)
        style.configure("Section.TLabel", background=BG_PANEL, foreground=TEXT_SECONDARY, font=FONT_SECTION)
        style.configure("BigNumber.TLabel", background=BG_CARD, foreground=ACCENT, font=FONT_BIG_NUMBER)
        style.configure("Muted.TLabel", background=BG_PANEL, foreground=TEXT_MUTED, font=FONT_SMALL)

        style.configure("Accent.TButton", background=ACCENT, foreground="#04120f",
                         font=FONT_BODY_BOLD, padding=(16, 8), borderwidth=0)
        style.map("Accent.TButton", background=[("active", ACCENT_DIM)])

        style.configure("Danger.TButton", background=DANGER, foreground="#1a0508",
                         font=FONT_BODY_BOLD, padding=(16, 8), borderwidth=0)
        style.map("Danger.TButton", background=[("active", "#c93f5c")])

        style.configure("Dash.Horizontal.TScale", background=BG_PANEL,
                         troughcolor=BG_CARD, sliderthickness=14)

        style.configure("Dash.Treeview", background=BG_CARD, fieldbackground=BG_CARD,
                         foreground=TEXT_PRIMARY, rowheight=26, borderwidth=0, font=FONT_BODY)
        style.configure("Dash.Treeview.Heading", background=BG_PANEL,
                         foreground=TEXT_SECONDARY, font=FONT_BODY_BOLD, borderwidth=0)
        style.map("Dash.Treeview", background=[("selected", BG_CARD_HOVER)])

    # ------------------------------------------------------------------
    def _build_layout(self):
        self._build_header()

        body = ttk.Frame(self.root, style="TFrame")
        body.pack(fill="both", expand=True, padx=PAD, pady=(0, PAD))
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        self._build_video_panel(body)
        self._build_side_panel(body)
        self._build_controls()

    def _build_header(self):
        header = tk.Frame(self.root, bg=BG_PANEL, height=64)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        left = tk.Frame(header, bg=BG_PANEL)
        left.pack(side="left", padx=PAD)
        tk.Label(left, text="●", fg=ACCENT, bg=BG_PANEL, font=(FONT_FAMILY, 18)).pack(side="left", padx=(0, 6))
        tk.Label(left, text="Face Expression & Mood Analyzer", fg=TEXT_PRIMARY,
                 bg=BG_PANEL, font=FONT_TITLE).pack(side="left")
        tk.Label(left, text="  MediaPipe + OpenCV", fg=TEXT_MUTED,
                 bg=BG_PANEL, font=FONT_SUBTITLE).pack(side="left", padx=(8, 0))

        right = tk.Frame(header, bg=BG_PANEL)
        right.pack(side="right", padx=PAD)
        self.status_dot = tk.Label(right, text="●", fg=TEXT_MUTED, bg=BG_PANEL, font=(FONT_FAMILY, 12))
        self.status_dot.pack(side="left", padx=(0, 4))
        self.status_label = tk.Label(right, text="Camera Stopped", fg=TEXT_SECONDARY,
                                      bg=BG_PANEL, font=FONT_BODY_BOLD)
        self.status_label.pack(side="left", padx=(0, 20))
        self.fps_label = tk.Label(right, text="FPS: --", fg=TEXT_MUTED, bg=BG_PANEL, font=FONT_MONO)
        self.fps_label.pack(side="left")

    def _build_video_panel(self, parent):
        card = tk.Frame(parent, bg=BG_PANEL)
        card.grid(row=0, column=0, sticky="nsew", padx=(0, PAD))

        tk.Label(card, text="LIVE FEED", bg=BG_PANEL, fg=TEXT_SECONDARY,
                 font=FONT_SECTION).pack(anchor="w", padx=PAD, pady=(PAD, 4))

        video_frame = tk.Frame(card, bg="#000000", bd=0)
        video_frame.pack(fill="both", expand=True, padx=PAD, pady=(0, PAD))

        self.video_label = tk.Label(video_frame, bg="#000000")
        self.video_label.pack(fill="both", expand=True)
        self._set_placeholder_frame()

    def _build_side_panel(self, parent):
        panel = tk.Frame(parent, bg=BG_PANEL)
        panel.grid(row=0, column=1, sticky="nsew")

        canvas = tk.Canvas(panel, bg=BG_PANEL, highlightthickness=0)
        scrollbar = ttk.Scrollbar(panel, orient="vertical", command=canvas.yview)
        self.scroll_frame = tk.Frame(canvas, bg=BG_PANEL)

        self.scroll_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw", width=SIDE_PANEL_WIDTH)
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self._build_summary_cards(self.scroll_frame)
        self._build_face_table(self.scroll_frame)
        self._build_mood_bars(self.scroll_frame)
        self._build_emoji_panel(self.scroll_frame)

    def _build_summary_cards(self, parent):
        wrap = tk.Frame(parent, bg=BG_PANEL)
        wrap.pack(fill="x", padx=PAD, pady=(PAD, 6))

        self.faces_card_val = self._stat_card(wrap, "FACES DETECTED", "0")
        self.eyes_open_card_val = self._stat_card(wrap, "EYES OPEN", "0")
        self.eyes_closed_card_val = self._stat_card(wrap, "EYES CLOSED", "0")

    def _stat_card(self, parent, title, value):
        card = tk.Frame(parent, bg=BG_CARD)
        card.pack(side="left", fill="both", expand=True, padx=4)
        tk.Label(card, text=title, bg=BG_CARD, fg=TEXT_MUTED, font=FONT_SMALL).pack(anchor="w", padx=10, pady=(10, 0))
        val_label = tk.Label(card, text=value, bg=BG_CARD, fg=ACCENT, font=FONT_BIG_NUMBER)
        val_label.pack(anchor="w", padx=10, pady=(0, 10))
        return val_label

    def _build_face_table(self, parent):
        wrap = tk.Frame(parent, bg=BG_PANEL)
        wrap.pack(fill="x", padx=PAD, pady=(6, 6))

        tk.Label(wrap, text="DETECTED FACES", bg=BG_PANEL, fg=TEXT_SECONDARY,
                 font=FONT_SECTION).pack(anchor="w", pady=(0, 6))

        columns = ("id", "left_eye", "right_eye", "emotion")
        self.face_tree = ttk.Treeview(wrap, columns=columns, show="headings", height=5, style="Dash.Treeview")
        for col, label, w in [
            ("id", "Face", 50), ("left_eye", "Left Eye", 90),
            ("right_eye", "Right Eye", 90), ("emotion", "Emotion", 100),
        ]:
            self.face_tree.heading(col, text=label)
            self.face_tree.column(col, width=w, anchor="center")
        self.face_tree.pack(fill="x")

    def _build_mood_bars(self, parent):
        wrap = tk.Frame(parent, bg=BG_PANEL)
        wrap.pack(fill="x", padx=PAD, pady=(10, 6))

        header = tk.Frame(wrap, bg=BG_PANEL)
        header.pack(fill="x")
        tk.Label(header, text="MOOD BREAKDOWN (Primary Face)", bg=BG_PANEL,
                 fg=TEXT_SECONDARY, font=FONT_SECTION).pack(anchor="w")

        self.mood_bar_widgets = {}
        for emo in EMOTIONS:
            row = tk.Frame(wrap, bg=BG_PANEL)
            row.pack(fill="x", pady=4)

            tk.Label(row, text=emo, bg=BG_PANEL, fg=TEXT_PRIMARY, font=FONT_BODY,
                     width=10, anchor="w").pack(side="left")

            bar_bg = tk.Frame(row, bg=BG_CARD, height=14)
            bar_bg.pack(side="left", fill="x", expand=True, padx=8)
            bar_bg.pack_propagate(False)
            bar_fill = tk.Frame(bar_bg, bg=EMOTION_COLORS[emo], height=14, width=0)
            bar_fill.place(x=0, y=0, relheight=1, width=0)

            pct_label = tk.Label(row, text="0%", bg=BG_PANEL, fg=TEXT_SECONDARY,
                                  font=FONT_MONO, width=5, anchor="e")
            pct_label.pack(side="left")

            self.mood_bar_widgets[emo] = {"bg": bar_bg, "fill": bar_fill, "label": pct_label}

    def _build_emoji_panel(self, parent):
        wrap = tk.Frame(parent, bg=BG_PANEL)
        wrap.pack(fill="x", padx=PAD, pady=(10, PAD))

        tk.Label(wrap, text="REACTION EMOJI", bg=BG_PANEL, fg=TEXT_SECONDARY,
                 font=FONT_SECTION).pack(anchor="w", pady=(0, 6))

        card = tk.Frame(wrap, bg=BG_CARD)
        card.pack(fill="x")

        self.emoji_canvas = tk.Label(card, bg=BG_CARD)
        self.emoji_canvas.pack(pady=14)

        self.emoji_text = tk.Label(card, text="Neutral", bg=BG_CARD, fg=TEXT_PRIMARY, font=FONT_SECTION)
        self.emoji_text.pack(pady=(0, 14))

        self._update_emoji("Neutral")

    def _build_controls(self):
        bar = tk.Frame(self.root, bg=BG_PANEL, height=76)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)

        left = tk.Frame(bar, bg=BG_PANEL)
        left.pack(side="left", padx=PAD, pady=10)

        self.start_btn = ttk.Button(left, text="▶  Start Camera", style="Accent.TButton",
                                     command=self.start_camera)
        self.start_btn.pack(side="left", padx=(0, 8))

        self.stop_btn = ttk.Button(left, text="■  Stop Camera", style="Danger.TButton",
                                    command=self.stop_camera, state="disabled")
        self.stop_btn.pack(side="left", padx=(0, 20))

        ttk.Checkbutton(left, text="Show Face Mesh", variable=self.show_landmarks).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(left, text="Mirror", variable=self.mirror_feed).pack(side="left")

        right = tk.Frame(bar, bg=BG_PANEL)
        right.pack(side="right", padx=PAD, pady=6)

        self._build_slider(right, "Eye Sensitivity", 0.15, 0.32, self.engine.ear_threshold, self._on_ear_change)
        self._build_slider(right, "Smile Sensitivity", 0.3, 2.5, self.engine.smile_sensitivity, self._on_smile_change)
        self._build_slider(right, "Brow Sensitivity", 0.3, 2.5, self.engine.brow_sensitivity, self._on_brow_change)

    def _build_slider(self, parent, label, lo, hi, default, callback):
        col = tk.Frame(parent, bg=BG_PANEL)
        col.pack(side="left", padx=14)
        tk.Label(col, text=label, bg=BG_PANEL, fg=TEXT_MUTED, font=FONT_SMALL).pack(anchor="w")
        scale = ttk.Scale(col, from_=lo, to=hi, value=default, orient="horizontal",
                           length=140, style="Dash.Horizontal.TScale",
                           command=lambda v: callback(float(v)))
        scale.pack()

    def _on_ear_change(self, v):
        self.engine.ear_threshold = v

    def _on_smile_change(self, v):
        self.engine.smile_sensitivity = v

    def _on_brow_change(self, v):
        self.engine.brow_sensitivity = v

    # ------------------------------------------------------------------
    def start_camera(self):
        if self.running:
            return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror(
                "Camera Error",
                "Could not open the webcam. Check that it's connected and not "
                "in use by another application.",
            )
            self.cap = None
            return

        self.running = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status_label.config(text="Camera Running", fg=ACCENT)
        self.status_dot.config(fg=ACCENT)
        self._last_frame_time = time.time()
        self._update_frame()

    def stop_camera(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status_label.config(text="Camera Stopped", fg=TEXT_SECONDARY)
        self.status_dot.config(fg=TEXT_MUTED)
        self.fps_label.config(text="FPS: --")
        self._set_placeholder_frame()
        self._reset_side_panel()

    def on_close(self):
        self.stop_camera()
        self.engine.close()
        self.root.destroy()

    # ------------------------------------------------------------------
    def _update_frame(self):
        if not self.running or self.cap is None:
            return

        ok, frame = self.cap.read()
        if not ok:
            self.root.after(30, self._update_frame)
            return

        if self.mirror_feed.get():
            frame = cv2.flip(frame, 1)

        faces = self.engine.process(frame)
        self._draw_overlays(frame, faces)
        self._update_side_panel(faces)
        self._render_frame(frame)
        self._update_fps()

        self.root.after(15, self._update_frame)

    def _draw_overlays(self, frame, faces):
        for i, face in enumerate(faces):
            x, y, w, h = face.bbox
            color = self._bgr(EMOTION_COLORS.get(face.dominant_emotion, "#8d99ae"))
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            label = f"#{i+1} {face.dominant_emotion}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x, y - th - 12), (x + tw + 10, y), color, -1)
            cv2.putText(frame, label, (x + 5, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (15, 15, 20), 2, cv2.LINE_AA)

            eye_txt = f"L:{'Open' if face.left_eye_open else 'Closed'}  R:{'Open' if face.right_eye_open else 'Closed'}"
            cv2.putText(frame, eye_txt, (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)

            if self.show_landmarks.get():
                for (lx, ly) in face.landmarks_px[::3]:
                    cv2.circle(frame, (int(lx), int(ly)), 1, (0, 212, 170), -1)

    @staticmethod
    def _bgr(hex_color):
        hex_color = hex_color.lstrip("#")
        r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
        return (b, g, r)

    def _render_frame(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)

        target_w = max(self.video_label.winfo_width(), 480)
        target_h = max(self.video_label.winfo_height(), 360)
        img_ratio = img.width / img.height
        box_ratio = target_w / target_h
        if img_ratio > box_ratio:
            new_w = target_w
            new_h = int(target_w / img_ratio)
        else:
            new_h = target_h
            new_w = int(target_h * img_ratio)
        img = img.resize((max(new_w, 1), max(new_h, 1)))

        tk_img = ImageTk.PhotoImage(image=img)
        self.video_label.configure(image=tk_img)
        self.video_label.image = tk_img

    def _set_placeholder_frame(self):
        self.video_label.configure(
            image="", text="Camera feed will appear here.\nClick 'Start Camera' to begin.",
            fg=TEXT_MUTED, bg="#000000", font=FONT_BODY,
        )

    def _update_fps(self):
        now = time.time()
        dt = now - self._last_frame_time
        self._last_frame_time = now
        if dt > 0:
            inst_fps = 1.0 / dt
            self._fps = self._fps * 0.8 + inst_fps * 0.2 if self._fps else inst_fps
            self.fps_label.config(text=f"FPS: {self._fps:.1f}")

    # ------------------------------------------------------------------
    def _update_side_panel(self, faces):
        self.faces_card_val.config(text=str(len(faces)))

        eyes_open = sum(int(f.left_eye_open) + int(f.right_eye_open) for f in faces)
        eyes_closed = sum(int(not f.left_eye_open) + int(not f.right_eye_open) for f in faces)
        self.eyes_open_card_val.config(text=str(eyes_open))
        self.eyes_closed_card_val.config(text=str(eyes_closed))

        for row in self.face_tree.get_children():
            self.face_tree.delete(row)
        for i, f in enumerate(faces):
            self.face_tree.insert("", "end", values=(
                f"#{i+1}",
                "Open" if f.left_eye_open else "Closed",
                "Open" if f.right_eye_open else "Closed",
                f.dominant_emotion,
            ))

        if faces:
            primary = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
            self._update_mood_bars(primary.mood_scores)
            self._update_emoji(primary.dominant_emotion)
        else:
            self._update_mood_bars({e: 0 for e in EMOTIONS})
            self._update_emoji("Neutral")

    def _update_mood_bars(self, scores):
        for emo in EMOTIONS:
            pct = scores.get(emo, 0)
            widgets = self.mood_bar_widgets[emo]
            bg_width = widgets["bg"].winfo_width() or 200
            fill_w = int(bg_width * (pct / 100.0))
            widgets["fill"].place(x=0, y=0, relheight=1, width=fill_w)
            widgets["label"].config(text=f"{pct:.0f}%")

    def _update_emoji(self, emotion):
        if emotion == self._last_emoji_key:
            return
        self._last_emoji_key = emotion
        img = get_emoji_image(emotion, size=140)
        self._emoji_tk_img = ImageTk.PhotoImage(img)
        self.emoji_canvas.configure(image=self._emoji_tk_img)
        self.emoji_text.config(text=emotion, fg=EMOTION_COLORS.get(emotion, TEXT_PRIMARY))

    def _reset_side_panel(self):
        self._update_side_panel([])


# ======================================================================
# ENTRY POINT
# ======================================================================
def main():
    root = tk.Tk()
    app = FaceEmotionApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()