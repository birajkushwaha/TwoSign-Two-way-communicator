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
import os
import string
import mediapipe as mp
import time

# === MEDIAPIPE SETUP ===
mp_hands = mp.solutions.hands
# Focus on 1 hand as requested
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=1, 
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils

# === DIRECTORY SETUP ===
mode = 'trainingData'
MAIN_DIR = 'landmark_data'
directory = os.path.join(MAIN_DIR, mode)

classes = ['0'] + list(string.ascii_uppercase)

for cls in classes:
    folder_path = os.path.join(directory, cls)
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

# === STATE ===
current_label_idx = 0
current_label = classes[current_label_idx]

# === SEQUENCE SETTINGS ===
SEQUENCE_LENGTH = 20
recording = False          # True while capturing frames
sequence_frames = []       # accumulates valid frames during recording
hud_status = "READY"       # displayed on HUD
last_save_time = 0
SAVE_DELAY = 0.8

# === WINDOWS FIX: Add CAP_DSHOW for fast startup ===
print("Opening camera (Backend: DSHOW)...")
capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not capture.isOpened():
    print("Error: Camera not found or busy.")
    exit()

def get_next_index(label):
    """Return the next file index for a label."""
    folder = os.path.join(directory, label)
    # Filter for .npy files
    files = [f for f in os.listdir(folder) if f.endswith('.npy')]
    return len(files)

def normalize_landmarks(flat):
    wx, wy, wz = flat[0], flat[1], flat[2]

    translated = []
    for i in range(0, len(flat), 3):
        translated.extend([flat[i]-wx, flat[i+1]-wy, flat[i+2]-wz])

    x9, y9, z9 = translated[27], translated[28], translated[29]
    scale = (x9*x9 + y9*y9 + z9*z9) ** 0.5
    if scale < 1e-6:
        return None

    return [v/scale for v in translated]


def get_hand_landmarks(results):
    """
    Returns normalized (63,) landmark vector
    """
    if not results.multi_hand_landmarks:
        return None

    hand_lms = results.multi_hand_landmarks[0]
    handedness = results.multi_handedness[0].classification[0].label

    flat = []
    is_left = (handedness == "Right")  # mirrored camera logic

    for lm in hand_lms.landmark:
        x = (1.0 - lm.x) if is_left else lm.x
        flat.extend([x, lm.y, lm.z])

    # IMPORTANT — normalize AFTER full frame built
    flat = normalize_landmarks(flat)
    return flat

print(f"\n--- Data collection for ONE HAND (.NPY format) ---")
print(f"Each record creates one (20, 63) array file.")
print(f"Controls: [S] Record Sequence (20 frames)  [N] Next Label  [Q] Quit")

while True:
    ret, frame = capture.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    current_landmarks = None
    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
        current_landmarks = get_hand_landmarks(results)

    # === RECORDING LOGIC ===
    if recording:
        if current_landmarks is not None:

            # Safety: skip invalid normalized frames
            if len(current_landmarks) != 63:
                continue

            sequence_frames.append(current_landmarks)
            captured = len(sequence_frames)
            hud_status = f"RECORDING ({captured}/{SEQUENCE_LENGTH})"
            
            if captured == SEQUENCE_LENGTH:
                # Cooldown check to avoid duplicate sequences
                now = time.time()
                if now - last_save_time < SAVE_DELAY:
                    print("Too fast — move hand and record again")
                    recording = False
                    sequence_frames = []
                    hud_status = "COOLDOWN"
                    continue
                last_save_time = now

                idx = get_next_index(current_label)
                folder_path = os.path.join(directory, current_label)
                filename = os.path.join(folder_path, f"{idx}.npy")
                
                try:
                    # Save the entire sequence as a single .npy file
                    sequence_data = np.array(sequence_frames, dtype=np.float32) # Shape: (20, 63)
                    np.save(filename, sequence_data)
                            
                    print(f"✅ Saved (20, 63) sequence for '{current_label}' to: {filename}")
                    hud_status = "SAVED"
                except Exception as e:
                    print(f"❌ Error writing file: {e}")
                    hud_status = "ERROR"
                
                recording = False
                sequence_frames = []
        else:
            # If hand lost during recording, reset to avoid bad data
            recording = False
            sequence_frames = []
            hud_status = "LOST TRACKING"
            print("\n⚠ Hand lost - Recording cancelled.")

    # === HUD ===
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (280, 100), (40, 40, 40), -1)
    cv2.putText(frame, f"Label  : {current_label}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
    sample_count = get_next_index(current_label)
    cv2.putText(frame, f"Samples: {sample_count}", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

    # Status color
    s_col = (200, 200, 200)
    if "RECORDING" in hud_status: s_col = (0, 165, 255)
    elif hud_status == "SAVED": s_col = (0, 255, 0)
    elif hud_status in ("ERROR", "LOST TRACKING", "COOLDOWN"): s_col = (0, 0, 255)
    
    cv2.putText(frame, hud_status, (10, 90), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, s_col, 2)

    cv2.putText(frame, "[S] Record  [N] Next  [Q] Quit", (10, h - 15), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.imshow("Signify Collector", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q') or key == 27:
        break
    elif key == ord('n'):
        if recording:
            print("⚠ Cannot change label while recording")
            continue

        current_label_idx = (current_label_idx + 1) % len(classes)
        current_label = classes[current_label_idx]
        hud_status = "READY"
        print(f"▶ Switched to: {current_label}")
    elif key == ord('s'):
        if not recording:
            if current_landmarks:
                recording = True
                sequence_frames = []
                hud_status = "RECORDING (0/20)"
                print(f"● Recording started for '{current_label}'...")
            else:
                hud_status = "NO HAND DETECTED"

capture.release()
cv2.destroyAllWindows()
