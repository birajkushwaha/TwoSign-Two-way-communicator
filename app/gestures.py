import mediapipe as mp
import cv2
import numpy as np

# Vivid BGR colors that cycle with each new letter committed
BOX_COLORS = [
    (255, 80,  80 ),  # Electric Blue
    (80,  255, 180),  # Neon Green
    (255, 80,  220),  # Hot Pink
    (80,  220, 255),  # Cyan
    (80,  80,  255),  # Red-Orange
    (180, 255, 80 ),  # Lime
    (255, 180, 80 ),  # Sky Blue
    (220, 80,  255),  # Purple
]

class HandTracker:
    def __init__(self, max_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.45):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self._color_index = 0  # cycles with each new letter

    def next_color(self):
        """Advance to the next box color. Call this when a new letter is committed."""
        self._color_index = (self._color_index + 1) % len(BOX_COLORS)

    def process(self, frame, label=None, confidence=None):
        """
        Processes a frame and returns landmarks and handedness.
        label      : current committed letter (e.g. 'A') — shown on box
        confidence : float 0-1 confidence score — shown on box
        Note: The frame passed here should ALREADY be flipped for mirror view.
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        landmarks = None
        handedness = None

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            handedness = results.multi_handedness[0].classification[0].label

            # Extract flat (63,) feature vector
            coords = []
            for lm in hand_landmarks.landmark:
                coords.extend([lm.x, lm.y, lm.z])
            landmarks = np.array(coords, dtype=np.float32)

            h, w, _ = frame.shape
            box_color  = BOX_COLORS[self._color_index]
            neon_green = (129, 185, 16)

            # ── Bounding Box ─────────────────────────────────────────────────
            xs = [lm.x for lm in hand_landmarks.landmark]
            ys = [lm.y for lm in hand_landmarks.landmark]
            pad = 0.04  # normalized padding
            x1 = max(0, int((min(xs) - pad) * w))
            y1 = max(0, int((min(ys) - pad) * h))
            x2 = min(w, int((max(xs) + pad) * w))
            y2 = min(h, int((max(ys) + pad) * h))

            # Outer glow (thicker, slightly transparent feel)
            cv2.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), box_color, 2)
            # Inner sharp border
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)

            # ── Label tag (letter + confidence) ──────────────────────────────
            if label:
                conf_pct = f"{int((confidence or 0) * 100)}%"
                tag_text = f"{label}: {conf_pct}"
            else:
                tag_text = None

            if tag_text:
                font       = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.75
                thickness  = 2
                (tw, th), baseline = cv2.getTextSize(tag_text, font, font_scale, thickness)

                # Tag background pill
                tag_x1 = x1
                tag_y1 = max(0, y1 - th - baseline - 8)
                tag_x2 = x1 + tw + 10
                tag_y2 = y1

                cv2.rectangle(frame, (tag_x1, tag_y1), (tag_x2, tag_y2), box_color, -1)
                cv2.putText(
                    frame, tag_text,
                    (tag_x1 + 5, tag_y2 - baseline - 2),
                    font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA
                )

            # ── Futuristic Neon Skeleton ─────────────────────────────────────────
            current_glow_color = box_color 
            
            # 1. Draw connections (Lines)
            for connection in self.mp_hands.HAND_CONNECTIONS:
                p1_idx, p2_idx = connection
                lm1 = hand_landmarks.landmark[p1_idx]
                lm2 = hand_landmarks.landmark[p2_idx]
                pt1 = (int(lm1.x * w), int(lm1.y * h))
                pt2 = (int(lm2.x * w), int(lm2.y * h))
                
                # Dynamic outer glow (using current box color)
                cv2.line(frame, pt1, pt2, current_glow_color, 4, cv2.LINE_AA)
                # Outer white aura
                cv2.line(frame, pt1, pt2, (255, 255, 255), 2, cv2.LINE_AA)
                # Sharp inner core
                cv2.line(frame, pt1, pt2, (255, 255, 255), 1, cv2.LINE_AA)

            # 2. Draw landmarks (Joints)
            for i, lm in enumerate(hand_landmarks.landmark):
                pt = (int(lm.x * w), int(lm.y * h))
                
                # Base glow
                cv2.circle(frame, pt, 6, current_glow_color, -1, cv2.LINE_AA)
                # White center
                cv2.circle(frame, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
                
                # Special styling for pulse points (fingertips)
                if i in [4, 8, 12, 16, 20]:
                    cv2.circle(frame, pt, 8, current_glow_color, 1, cv2.LINE_AA)

        return landmarks, handedness, frame