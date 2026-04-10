# 🤟 TwoSign: Two-Way Communicator

**TwoSign** is a professional-grade, real-time communication tool designed to bridge the gap between Sign Language users and the hearing community. By utilizing advanced computer vision and optimized deep learning models, TwoSign provides a fluid, high-confidence translation of sign gestures into text and speech.

## ✨ Key Features

- **Real-Time Recognition:** High-speed detection of both sign language alphabets and complex words using MediaPipe and TensorFlow.
- **Dual-Hand Support:** Optimized for both single and double-handed gestures to ensure comprehensive communication.
- **Two-Way Communication:** 
    - **Sign-to-Text/Speech:** Translates movements into readable text and audible speech.
    - **Interactive UI:** A modern, premium interface designed for maximum accessibility and visual appeal.
- **Intelligent Word Prediction:** Predictive text algorithms to speed up communication and handle complex sentence structures.
- **Gesture Stabilization:** Advanced stabilization techniques to reduce flickering and increase recognition confidence.

## 🛠️ Tech Stack

- **Core:** Python
- **Computer Vision:** MediaPipe / OpenCV
- **Deep Learning:** TensorFlow / Keras
- **UI Framework:** Kivy / KivyMD (Custom Polished UI)
- **Natural Language Processing:** Custom word prediction and text buffering systems.

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Webcam

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/birajkushwaha/TwoSign-Two-way-communicator.git
   ```
2. Install dependencies:
   ```bash
   pip install opencv-python==4.8.1.78 mediapipe==0.10.21 tensorflow==2.19.1 numpy==1.26.4 customtkinter==5.2.2 pyttsx3==2.99 SpeechRecognition==3.14.3 PyAudio==0.2.14 protobuf==4.25.3
   ```

3. Run the application:
   ```bash
   python app/main.py
   ```
4. ## 📱 Download App
You can download and test the app here:
https://github.com/birajkushwaha/TwoSign-Two-way-communicator/releases/download/V1.1/TwoSign.exe


## 📂 Project Structure

- `app/`: Core application logic, UI, and recognition systems.
- `Models/`: Trained deep learning models for sign recognition.
- `landmark_data/`: Dataset and processing scripts.
- `train_alphabet.py`: Training script for the alphabet recognition model.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---
*Developed by **Biraj Kushwaha** with ❤️ to empower communication.*
