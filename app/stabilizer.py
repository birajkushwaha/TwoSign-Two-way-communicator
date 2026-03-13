from collections import deque, Counter
import numpy as np
import time

class PredictionStabilizer:
    """
    Motion-tolerant stabilizer using a voting window.
    Instead of requiring the hand to be completely still, it collects predictions
    from a rolling window and commits the most-voted letter above a confidence
    threshold — allowing recognition even during fast hand motion.
    """
    def __init__(self, stability_frames=6, stability_threshold=0.045, debounce_seconds=1.2,
                 vote_window=5, vote_min_agree=4, motion_predict=True):
        # Legacy wrist-stability params (used for UI feedback only now)
        self.stability_frames    = stability_frames
        self.stability_threshold = stability_threshold
        self.debounce_seconds    = debounce_seconds

        # Voting window for motion-tolerant prediction
        self.vote_window    = vote_window      # how many predictions to collect
        self.vote_min_agree = vote_min_agree   # minimum votes for a letter to win
        self.motion_predict = motion_predict   # if True, predict even while moving

        self.wrist_history   = deque(maxlen=stability_frames)
        self.vote_buffer     = deque(maxlen=vote_window)   # (letter, conf) pairs
        self.last_predicted  = None
        self.last_pred_time  = 0.0

    # ── Wrist-motion check (used only for the UI "HOLD STEADY" hint) ──────────
    def is_stable(self, current_wrist):
        """
        Returns True if the wrist appears still.
        Used for UI state display, NOT to gate predictions.
        """
        self.wrist_history.append(current_wrist)
        if len(self.wrist_history) < self.stability_frames:
            return False
        positions = np.array(self.wrist_history)
        motion = np.max(np.std(positions, axis=0))
        return motion < self.stability_threshold

    def get_motion_score(self):
        """Returns a 0-1 score where 0=still, 1=very fast motion."""
        if len(self.wrist_history) < 2:
            return 0.0
        positions = np.array(self.wrist_history)
        motion = np.max(np.std(positions, axis=0))
        return min(1.0, motion / (self.stability_threshold * 4))

    # ── Voting-based motion-tolerant commit ───────────────────────────────────
    def add_prediction(self, letter, conf):
        """
        Push a new (letter, conf) result into the vote buffer.
        Returns the committed letter if the vote window agrees, else None.
        """
        if letter is None:
            return None

        self.vote_buffer.append((letter, conf))

        if len(self.vote_buffer) < self.vote_min_agree:
            return None  # Not enough data yet

        votes = Counter(l for l, _ in self.vote_buffer)
        top_letter, top_count = votes.most_common(1)[0]

        if top_count >= self.vote_min_agree:
            # Extra confidence check: average confidence for winning letter
            avg_conf = np.mean([c for l, c in self.vote_buffer if l == top_letter])
            if avg_conf >= 0.72:  # higher threshold = fewer wrong letters
                if self.check_debounce(top_letter):
                    self.vote_buffer.clear()  # consume the vote window
                    return top_letter

        return None

    def check_debounce(self, letter):
        """
        Returns True if the letter is new or the debounce timer has expired.
        """
        now = time.time()
        different_from_last = (letter != self.last_predicted)
        debounce_ok = (now - self.last_pred_time) > self.debounce_seconds

        if different_from_last or debounce_ok:
            self.last_predicted = letter
            self.last_pred_time = now
            return True
        return False

    def reset(self):
        self.wrist_history.clear()
        self.vote_buffer.clear()
        self.last_predicted = None
        self.last_pred_time = 0.0