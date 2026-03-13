import google.protobuf.symbol_database as _symbol_database
import google.protobuf.message_factory as _message_factory

# -------------------------------------------------------------------------------
# PROTOBUF 5.0+ MONKEYPATCH
# -------------------------------------------------------------------------------
# Restores legacy methods removed in Protobuf 5.0+ that MediaPipe depends on.
_db = _symbol_database.Default()
if not hasattr(_db, 'GetPrototype'):
    _db.GetPrototype = _message_factory.GetMessageClass

if not hasattr(_message_factory.MessageFactory, 'GetPrototype'):
    _message_factory.MessageFactory.GetPrototype = _message_factory.GetMessageClass
# -------------------------------------------------------------------------------

import cv2
import numpy as np
import mediapipe as mp
import keras
import tensorflow as tf
from collections import deque
import time

# ---------------------------------------------
# CONFIG
# ---------------------------------------------
MODEL_PATH       = "Models/alphabet/best_model.keras"
LABELS_PATH      = "Models/alphabet/labels.npy"
SCALER_MEAN_PATH = "Models/alphabet/scaler_mean.npy"
SCALER_STD_PATH  = "Models/alphabet/scaler_std.npy"

SEQUENCE_LENGTH       = 20       # frames in LSTM window
CONFIDENCE_THRESHOLD  = 0.75     # min confidence to accept prediction
STABILITY_THRESHOLD   = 0.035    # max wrist delta (normalized) to be "still"
STABILITY_FRAMES      = 8       # consecutive stable frames required
DEBOUNCE_SECONDS      = 1.5      # seconds before same letter can repeat
INDEX_MCP_IDX         = 5        # MediaPipe landmark index for index finger MCP

# ---------------------------------------------
# LOAD ASSETS
# ---------------------------------------------
print("Loading model and artifacts...")
model        = keras.models.load_model(MODEL_PATH)
labels       = np.load(LABELS_PATH, allow_pickle=True)
scaler_mean  = np.load(SCALER_MEAN_PATH)
scaler_std   = np.load(SCALER_STD_PATH)
print(f"[INFO] Model loaded. Classes: {list(labels)}")

# ---------------------------------------------
# MEDIAPIPE SETUP
# ---------------------------------------------
mp_hands    = mp.solutions.hands
mp_drawing  = mp.solutions.drawing_utils
hands_model = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

# ---------------------------------------------
# STATE
# ---------------------------------------------
sequence_buffer   = deque(maxlen=SEQUENCE_LENGTH)   # rolling frame buffer
wrist_history     = deque(maxlen=STABILITY_FRAMES)  # for motion detection
stable_counter    = 0          # consecutive stable frames
predicted_sentence = ""        # accumulated output
last_predicted    = None       # last accepted letter
last_pred_time    = 0.0        # for debounce


# ---------------------------------------------
# NORMALIZATION PIPELINE
# ---------------------------------------------
def normalize_landmarks(landmarks_raw: np.ndarray, handedness_label: str) -> np.ndarray:
    """
    Full normalization pipeline matching training-time preprocessing.

    Parameters
    ----------
    landmarks_raw    : (63,) flat array — raw x,y,z for 21 landmarks
    handedness_label : MediaPipe reported handedness ('Left' or 'Right')

    Returns
    -------
    (63,) standardized feature vector
    """
    # 1. Reshape to (21, 3)
    pts = landmarks_raw.reshape(21, 3)

    # 2. Handedness correction — MediaPipe uses a mirrored camera feed.
    #    When it says "Right" it is actually the user's LEFT hand in real world.
    #    Training was done on the user's actual hand, so we mirror X to match.
    if handedness_label == "Right":
        pts[:, 0] = 1.0 - pts[:, 0]   # flip X within [0,1] space

    # 3. Wrist translation — move wrist (landmark 0) to origin
    wrist = pts[0].copy()
    pts   = pts - wrist                # all landmarks relative to wrist

    # 4. Scale normalization — divide by distance from wrist to index MCP
    #    This makes the feature vector scale-invariant (hand size / depth)
    scale = np.linalg.norm(pts[INDEX_MCP_IDX])
    if scale > 1e-6:
        pts = pts / scale

    # 5. Flatten back to (63,)
    features = pts.flatten()

    # 6. Dataset standardization — match training distribution
    features = (features - scaler_mean) / (scaler_std + 1e-8)

    return features


# ---------------------------------------------
# STABILITY DETECTION
# ---------------------------------------------
def is_hand_stable(current_wrist: np.ndarray) -> bool:
    """
    Returns True if the wrist has barely moved over the last STABILITY_FRAMES.
    `current_wrist` is the raw (x, y) pixel-normalized wrist position [0..1].
    """
    wrist_history.append(current_wrist)

    if len(wrist_history) < STABILITY_FRAMES:
        return False

    positions = np.array(wrist_history)          # (STABILITY_FRAMES, 2)
    motion    = np.max(np.std(positions, axis=0)) # max std across x / y
    return motion < STABILITY_THRESHOLD


# ---------------------------------------------
# PREDICTION
# ---------------------------------------------
def run_inference(sequence: np.ndarray):
    """
    Run the LSTM model on a (SEQUENCE_LENGTH, 63) sequence.
    Returns (letter, confidence) or (None, 0) if below threshold.
    """
    inp    = np.expand_dims(sequence, axis=0)   # (1, 20, 63)
    probs  = model.predict(inp, verbose=0)[0]   # (num_classes,)
    idx    = np.argmax(probs)
    conf   = probs[idx]
    letter = labels[idx]
    return (letter, float(conf)) if conf >= CONFIDENCE_THRESHOLD else (None, float(conf))


# ---------------------------------------------
# DISPLAY HELPERS
# ---------------------------------------------
def draw_ui(frame: np.ndarray, letter: str, conf: float,
            stable: bool, sentence: str) -> None:
    h, w = frame.shape[:2]

    # Stability indicator bar (top-left)
    bar_color = (0, 255, 0) if stable else (0, 100, 255)
    status    = "STABLE" if stable else "MOVING"
    cv2.rectangle(frame, (10, 10), (200, 50), bar_color, -1)
    cv2.putText(frame, status, (20, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    # Current prediction
    if letter:
        cv2.putText(frame, f"Letter: {letter}  ({conf*100:.1f}%)",
                    (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (50, 255, 50), 2)

    # Sentence (bottom of frame)
    sentence_display = f"Sentence: {sentence}_"
    cv2.rectangle(frame, (0, h - 60), (w, h), (30, 30, 30), -1)
    cv2.putText(frame, sentence_display, (10, h - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    # ESC hint
    cv2.putText(frame, "ESC: quit  |  SPACE: clear", (w - 320, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)


# ---------------------------------------------
# MAIN LOOP
# ---------------------------------------------
def main():
    global predicted_sentence, last_predicted, last_pred_time

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("[ERROR] Cannot open webcam.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("[INFO] Starting inference. Press ESC to quit, SPACE to clear sentence.")

    current_letter = None
    current_conf   = 0.0
    hand_stable    = False

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Dropped frame.")
            continue

        # Mirror display frame so it feels like a mirror to the user
        frame = cv2.flip(frame, 1)

        # Convert BGR -> RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands_model.process(rgb)

        current_letter = None
        current_conf   = 0.0
        hand_stable    = False

        if results.multi_hand_landmarks and results.multi_handedness:
            # -- Single hand only ------------------------------------------
            hand_lm    = results.multi_hand_landmarks[0]
            handedness = results.multi_handedness[0].classification[0].label
            # Note: after flipping the display frame MediaPipe still returns
            # the label relative to the un-flipped (original camera) view.
            # Our normalization handles this via the mirroring step.

            # Raw wrist position (normalized [0,1]) for stability check
            wrist_raw = np.array([
                hand_lm.landmark[0].x,
                hand_lm.landmark[0].y
            ])

            # Check stability BEFORE building features
            hand_stable = is_hand_stable(wrist_raw)

            # -- Build feature vector --------------------------------------
            raw_features = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_lm.landmark],
                dtype=np.float32
            ).flatten()   # (63,)

            features = normalize_landmarks(raw_features, handedness)
            sequence_buffer.append(features)

            # -- Predict only when conditions are met ----------------------
            buffer_full = len(sequence_buffer) == SEQUENCE_LENGTH

            if buffer_full and hand_stable:
                sequence = np.array(sequence_buffer, dtype=np.float32)  # (20, 63)
                letter, conf = run_inference(sequence)

                if letter is not None:
                    current_letter = letter
                    current_conf   = conf

                    now = time.time()
                    different_from_last = (letter != last_predicted)
                    debounce_ok         = (now - last_pred_time) > DEBOUNCE_SECONDS

                    # -- Gate: accept letter if new or debounce elapsed ----
                    if different_from_last or debounce_ok:
                        predicted_sentence += letter
                        last_predicted      = letter
                        last_pred_time      = now
                        print(f"[PRED] {letter}  ({conf*100:.1f}%)  ->  \"{predicted_sentence}\"")

            # Draw landmarks on display
            mp_drawing.draw_landmarks(
                frame, hand_lm, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 200, 255), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(255, 255, 0), thickness=2),
            )

        else:
            # No hand visible — reset buffers to avoid stale data
            sequence_buffer.clear()
            wrist_history.clear()

        # -- UI overlay ----------------------------------------------------
        draw_ui(frame, current_letter, current_conf, hand_stable, predicted_sentence)
        cv2.imshow("Sign Language Alphabet Recognition", frame)

        # -- Key handling --------------------------------------------------
        key = cv2.waitKey(1) & 0xFF
        if key == 27:        # ESC -> quit
            break
        elif key == 32:      # SPACE -> clear sentence
            predicted_sentence = ""
            last_predicted     = None
            print("[INFO] Sentence cleared.")
        elif key == 8:       # BACKSPACE -> delete last char
            predicted_sentence = predicted_sentence[:-1]
            print(f"[INFO] Backspace -> \"{predicted_sentence}\"")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Session ended.")


if __name__ == "__main__":
    main()