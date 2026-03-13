import cv2
import os
import time
import sys
from collections import deque
import customtkinter as ctk

# Protocol Buffers compatibility patch
import google.protobuf.symbol_database as _symbol_database
import google.protobuf.message_factory as _message_factory
_db = _symbol_database.Default()
if not hasattr(_db, 'GetPrototype'):
    _db.GetPrototype = _message_factory.GetMessageClass
if not hasattr(_message_factory.MessageFactory, 'GetPrototype'):
    _message_factory.MessageFactory.GetPrototype = _message_factory.GetMessageClass

from gestures import HandTracker
from recognizer import AlphabetRecognizer
from stabilizer import PredictionStabilizer
from text_buffer import TextBuffer
from word_predictor import WordPredictor
from speaker import Speaker
from ui import ModernUIManager
from listener import SpeechListener

def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, relative_path)

# Configuration & Paths
MODEL_DIR        = resource_path(os.path.join("Models", "alphabet"))
MODEL_PATH       = os.path.join(MODEL_DIR, "best_model.keras")
LABELS_PATH      = os.path.join(MODEL_DIR, "labels.npy")
SCALER_MEAN_PATH = os.path.join(MODEL_DIR, "scaler_mean.npy")
SCALER_STD_PATH  = os.path.join(MODEL_DIR, "scaler_std.npy")

class SignifyApp:
    def __init__(self):
        # Core Engine Modules
        self.tracker = HandTracker()
        self.recognizer = AlphabetRecognizer(MODEL_PATH, LABELS_PATH, SCALER_MEAN_PATH, SCALER_STD_PATH, confidence_threshold=0.95)
        # Motion-tolerant stabilizer: vote_window=5 frames must agree, debounce=0.9s
        self.stabilizer = PredictionStabilizer(
            stability_frames=6, stability_threshold=0.045, debounce_seconds=0.9,
            vote_window=5, vote_min_agree=3, motion_predict=True
        )
        self.buffer = TextBuffer() 
        self.predictor = WordPredictor()
        self.speaker = Speaker()
        
        # Application State
        self.state = "IDLE" 
        self.last_activity_time = time.time()
        self.last_hand_time = time.time()
        self.sentence_end_time = 0
        self.is_frozen = False
        self.auto_commit_triggered = False # Track if we've auto-selected the current word
        
        # Display & Session Buffers
        self.main_caption = ""
        self.prev_caption = ""
        self.current_source = "SIGN"
        self.full_sign_session = ""
        self.full_voice_session = ""
        self.suggestions = self.predictor.idle_suggestions[:]
        
        # Recognition Buffers
        # 10 frames instead of 20 — halves the reaction time while keeping accuracy
        self.sequence_buffer = deque(maxlen=10)
        self.hand_detected = False
        self.tracking_stable = False
        self.last_label = None      # for bounding box display
        self.last_conf  = 0.0
        
        # User Interface
        self.root = ctk.CTk()
        self.ui_mgr = ModernUIManager(
            self.root,
            on_clear=self.on_clear,
            on_toggle_voice=self.toggle_mic,
            on_exit=self.on_exit,
            on_select_suggestion=self.on_suggestion_select
        )

        # Keyboard Bindings for fast selection
        self.root.bind("<Key>", self.handle_keypress)

        # Audio & Video Input
        self.listener = SpeechListener(callback=self.handle_voice_result)
        self.current_camera_index = 0
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        # Detect available cameras and wire settings callbacks
        self.ui_mgr.camera_names = self._detect_cameras()
        self.ui_mgr.on_camera_change = self.switch_camera
        self.ui_mgr.on_noise_change = self.listener.set_noise_threshold

        self.update_loop()
        self.root.mainloop()

    def _detect_cameras(self):
        """Scans for available camera indices (0-4) and returns a list of names."""
        available = []
        for i in range(5):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                available.append(f"Camera {i}")
                cap.release()
        return available if available else ["Camera 0"]

    def switch_camera(self, index):
        """Switches the active camera to the given index."""
        self.cap.release()
        self.current_camera_index = index
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print(f"📷 Switched to Camera {index}")

    def handle_keypress(self, event):
        """Handle keyboard shortcuts for suggestion selection"""
        if event.char in ['1', '2', '3', '4', '5']:
            idx = int(event.char) - 1
            self.on_suggestion_select(idx)
        elif event.keysym == 'space':
            # Space selects the top suggestion immediately
            self.on_suggestion_select(0)

    def on_suggestion_select(self, index):
        """Commits a specific suggestion from the list"""
        if 0 <= index < len(self.suggestions):
            selected_word = self.suggestions[index]
            self.buffer.commit_word(selected_word)
            self.full_sign_session += f"{selected_word} "
            self.speaker.speak(selected_word)
            self.suggestions = self.predictor.idle_suggestions[:]
            self.last_activity_time = time.time()

    def handle_voice_result(self, text):
        """Callback for completed voice recognition"""
        self.root.after(0, lambda: self.process_sentence(text, 'VOICE'))

    def process_sentence(self, text, source):
        """Processes finalized sentences from Sign or Voice"""
        if not text.strip(): return
        
        self.prev_caption = text
        self.main_caption = text
        self.current_source = source
        self.is_frozen = True
        self.sentence_end_time = time.time()
        
        # Log to sessions (Keeps last 50 entries)
        target_session = 'full_voice_session' if source == 'VOICE' else 'full_sign_session'
        current_content = getattr(self, target_session)
        updated_content = current_content + f"• {text}\n"
        lines = updated_content.strip().split("\n")
        if len(lines) > 50:
            updated_content = "\n".join(lines[-50:]) + "\n"
        setattr(self, target_session, updated_content)

    def toggle_mic(self):
        if self.listener.continuous_listening:
            self.listener.stop()
        else:
            self.listener.start()

    def on_clear(self):
        self.main_caption = ""
        self.prev_caption = ""
        self.full_sign_session = ""
        self.full_voice_session = ""
        self.buffer.clear()
        self.suggestions = []
        self.ui_mgr.shake_captions()

    def on_exit(self):
        self.listener.stop()
        self.cap.release()
        self.root.destroy()

    def update_loop(self):
        """Main application logic loop"""
        ret, frame = self.cap.read()
        if not ret: return
        
        now = time.time()
        frame = cv2.flip(frame, 1)
        landmarks, handedness, frame = self.tracker.process(
            frame, label=self.last_label, confidence=self.last_conf
        )

        current_char = None
        current_conf = 0.0
        new_state = "IDLE"
        detection_msg = "NO HAND DETECTED"
        
        # Hand Tracking & Recognition — smart motion gate approach
        if landmarks is not None:
            self.hand_detected = True
            self.last_hand_time = now
            wrist_pos = landmarks[0:2]

            is_stable = self.stabilizer.is_stable(wrist_pos)
            motion_score = self.stabilizer.get_motion_score()

            if is_stable:
                new_state = "SIGNING"
                detection_msg = "TRACKING STABLE"
            elif motion_score > 0.4:
                new_state = "PROCESSING"
                detection_msg = "HAND IN MOTION"
            else:
                new_state = "PROCESSING"
                detection_msg = "SLOWING DOWN..."

            # Normalize and append every frame
            normalized = self.recognizer.normalize(landmarks, handedness)
            self.sequence_buffer.append(normalized)

            # MOTION GATE: skip prediction during fast movement to avoid wrong letters
            # Only predict when hand is slow/still enough (motion_score <= 0.4)
            if len(self.sequence_buffer) >= 10 and motion_score <= 0.4:
                letter, conf = self.recognizer.predict(list(self.sequence_buffer))

                # Voting window commit
                committed = self.stabilizer.add_prediction(letter, conf)
                if committed:
                    current_char = committed
                    current_conf = conf
                    self.last_label = committed   # update box label
                    self.last_conf  = conf
                    self.tracker.next_color()     # cycle box color
                    self.buffer.push(committed)
                    self.last_activity_time = now
                    self.suggestions = self.predictor.get_suggestions(self.buffer.get_draft())
                    self.auto_commit_triggered = False # Reset trigger when new input arrives
                    self.ui_mgr.set_progress(0) # Reset UI progress
        else:
            self.hand_detected = False
            self.sequence_buffer.clear()
            self.stabilizer.reset()

            # 1. SMART WORD AUTO-COMMIT (1.2 seconds of no hand)
            auto_commit_progress = 0
            if not self.auto_commit_triggered and self.buffer.get_draft():
                time_diff = now - self.last_hand_time
                auto_commit_progress = min(1.0, time_diff / 1.2)

                if time_diff > 1.2:
                    if self.suggestions:
                        draft = self.buffer.get_draft()
                        if len(draft) > 1 or draft in ["I", "A"]:
                            self.on_suggestion_select(0)
                            self.auto_commit_triggered = True
                            auto_commit_progress = 0
            
            # 2. AUTO-SENTENCE FINALIZATION (3 seconds of no hand)
            if now - self.last_hand_time > 3.0:
                if self.buffer.confirmed_sentence.strip():
                    self.process_sentence(self.buffer.confirmed_sentence, 'SIGN')
                    self.buffer.clear()
                    self.suggestions = self.predictor.idle_suggestions[:]
                
                self.buffer.draft_word = ""
                self.auto_commit_triggered = False # Reset for next session
            
            self.ui_mgr.set_progress(auto_commit_progress)

        # Handle Microphone State
        if self.listener.continuous_listening:
            if new_state == "IDLE": new_state = "LISTENING"
            energy = (now * 5) % 1.0 if self.state == "LISTENING" else 0.1
            self.ui_mgr.animate_mic(energy if not self.is_frozen else 0.0)

        # Pause auto-commit timer if hand is actively moving
        if new_state == "PROCESSING":
            self.last_activity_time = now

        # Frozen caption persistence
        if self.is_frozen:
            if now - self.sentence_end_time > 3.0:
                self.is_frozen = False
                self.main_caption = ""
            elif now - self.sentence_end_time > 5.0:
                self.prev_caption = ""

        # Always refresh suggestions from current draft (or idle if empty)
        draft = self.buffer.get_draft()
        self.suggestions = self.predictor.get_suggestions(draft)

        # Update caption preview
        if not self.is_frozen:
            if draft or self.buffer.confirmed_sentence:
                # Fallback to the live draft letters if no prediction matches
                draft_word = self.suggestions[0] if (draft and self.suggestions) else draft
                self.main_caption = f"{self.buffer.confirmed_sentence}{draft_word}".strip()
            else:
                self.main_caption = ""
            self.current_source = "SIGN"

        # UI Synchronization
        self.ui_mgr.set_state(new_state, detection_msg)
        self.ui_mgr.update_video(frame, current_char, current_conf)
        self.ui_mgr.update_captions(self.main_caption, self.prev_caption, self.current_source)
        self.ui_mgr.update_sidebar_logic(self.full_sign_session, self.full_voice_session, self.suggestions)

        self.root.after(10, self.update_loop)

if __name__ == "__main__":
    SignifyApp()