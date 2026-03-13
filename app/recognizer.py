import numpy as np
import tensorflow as tf

class AlphabetRecognizer:
    def __init__(self, model_path, labels_path, mean_path, std_path, sequence_length=20, confidence_threshold=0.75):
        """Loads the TFLite/Keras model and standardization artifacts"""
        self.model = tf.keras.models.load_model(model_path)
        self.labels = np.load(labels_path, allow_pickle=True)
        self.mean = np.load(mean_path)
        self.std = np.load(std_path)
        self.sequence_length = sequence_length
        self.confidence_threshold = confidence_threshold
        print(f"[RECOGNIZER] Loaded model with {len(self.labels)} classes.")

    def normalize(self, landmarks_raw, handedness_label):
        """Preprocessing pipeline: Wrist-centering, scale normalization, and standardization"""
        pts = landmarks_raw.reshape(21, 3).copy()
        label = str(handedness_label).lower()
        
        # Mirror flip for right hand in mirrored feed
        if label == "right":
            pts[:, 0] = 1.0 - pts[:, 0]

        # Wrist translation & scale normalization
        wrist = pts[0].copy()
        pts = pts - wrist
        scale = np.linalg.norm(pts[5])
        if scale > 1e-6:
            pts = pts / scale

        # Standardize features
        features = pts.flatten()
        features = (features - self.mean) / (self.std + 1e-8)
        return features

    def predict(self, sequence_buffer):
        """Inference loop for current sliding window sequence"""
        # Convert to numpy array once for efficiency
        inp = np.array(sequence_buffer, dtype=np.float32)
        inp = np.expand_dims(inp, axis=0)
        
        # Using __call__ is significantly faster than .predict() for single samples in a loop
        probs = self.model(inp, training=False).numpy()[0]
        
        idx = np.argmax(probs)
        conf = probs[idx]
        letter = self.labels[idx]
        
        if conf >= self.confidence_threshold:
            return str(letter), float(conf)
        return None, float(conf)