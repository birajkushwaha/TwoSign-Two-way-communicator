import google.protobuf.symbol_database as _symbol_database
import google.protobuf.message_factory as _message_factory

# -------------------------------------------------------------------------------
# PROTOBUF 5.0+ MONKEYPATCH
# -------------------------------------------------------------------------------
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

# === CONFIG ===
MAIN_DIR = 'landmark_data/trainingData'
SEQUENCE_LENGTH = 20
INDEX_MCP_IDX = 5  # Matching inference app (Index finger)

# === MEDIAPIPE SETUP ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=1, 
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)
mp_drawing = mp.solutions.drawing_utils

# === CLASSES ===
CLASSES = ['0'] + list(string.ascii_uppercase)
current_label = 'A'

# === NORMALIZATION (EXACT SYNC WITH INFERENCE) ===
def get_normalized_features(hand_lms, handedness):
    # 1. Raw features (x,y,z * 21)
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms.landmark], dtype=np.float32)
    
    # 2. Mirroring Logic
    if handedness.lower() == "right":
        pts[:, 0] = 1.0 - pts[:, 0]
        
    # 3. Translation (Wrist at 0,0,0)
    wrist = pts[0].copy()
    pts = pts - wrist
    
    # 4. Scaling (Relative to Index MCP)
    scale = np.linalg.norm(pts[INDEX_MCP_IDX])
    if scale < 1e-6: return None
    pts = pts / scale
    
    return pts.flatten()

def get_sample_count(label):
    path = os.path.join(MAIN_DIR, label)
    if not os.path.exists(path): return 0
    return len([f for f in os.listdir(path) if f.endswith('.npy')])

def delete_last_sample(label):
    path = os.path.join(MAIN_DIR, label)
    files = sorted([f for f in os.listdir(path) if f.endswith('.npy')], key=lambda x: int(x.split('.')[0]))
    if files:
        os.remove(os.path.join(path, files[-1]))
        return True
    return False

# === MAIN LOOP ===
print(f"🚀 Collector Pro Started!")
print(f"Controls: [A-Z, 0] Select Label  [S] Save Sequence (20 frames)  [BACKSPACE] Undo Last  [ESC] Quit")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
recording = False
sequence_frames = []
status = "READY"
status_color = (0, 255, 0)

while True:
    ret, frame = cap.read()
    if not ret: continue
    
    frame = cv2.flip(frame, 1) # Mirror for display
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    
    current_features = None
    if results.multi_hand_landmarks:
        hand_lms = results.multi_hand_landmarks[0]
        handedness = results.multi_handedness[0].classification[0].label
        mp_drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
        current_features = get_normalized_features(hand_lms, handedness)

    # UI Construction
    h, w = frame.shape[:2]
    # Header
    cv2.rectangle(frame, (0,0), (w, 60), (30,30,30), -1)
    cv2.putText(frame, f"LABEL: {current_label} | SAMPLES: {get_sample_count(current_label)}", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    
    # Recording Progress
    if recording:
        if current_features is not None:
            sequence_frames.append(current_features)
            if len(sequence_frames) == SEQUENCE_LENGTH:
                idx = get_sample_count(current_label)
                np.save(os.path.join(MAIN_DIR, current_label, f"{idx}.npy"), np.array(sequence_frames))
                recording = False
                status = "SAVED!"
                status_color = (0, 255, 0)
            else:
                status = f"COLLECTING {len(sequence_frames)}/20"
                status_color = (0, 165, 255)
        else:
            recording = False
            status = "LOST HAND - RESET"
            status_color = (0, 0, 255)

    # Status Bar
    cv2.rectangle(frame, (0, h-40), (w, h), (20,20,20), -1)
    cv2.putText(frame, status, (20, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 1)

    cv2.imshow("Signify Collector Pro", frame)
    key = cv2.waitKey(1) & 0xFF
    
    if key == 27: break
    elif key == ord('s') and not recording:
        if current_features is not None:
            recording = True
            sequence_frames = []
        else:
            status = "NO HAND DETECTED"
            status_color = (0, 0, 255)
    elif key == 8: # Backspace
        if delete_last_sample(current_label):
            status = f"DELETED LAST {current_label}"
            status_color = (150, 0, 255)
    elif key == ord('0'): 
        current_label = '0'; status = "READY"
    elif chr(key).upper() in string.ascii_uppercase:
        current_label = chr(key).upper()
        status = "READY"

cap.release()
cv2.destroyAllWindows()
