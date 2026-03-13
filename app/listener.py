import speech_recognition as sr
import threading


class SpeechListener:
    def __init__(self, callback=None):
        """
        Initializes the speech listener.
        :param callback: A function to call when speech is recognized.
        """
        self.recognizer = sr.Recognizer()
        self.recognizer.energy_threshold = 300
        self.recognizer.dynamic_energy_threshold = False  # Manual control
        self.recognizer.pause_threshold = 0.8

        self.continuous_listening = False
        self.callback = callback
        self.microphone_index = None
        self.thread = None

    def set_noise_threshold(self, value):
        """
        Adjusts the energy threshold for noise filtering.
        Low value (100-300): Picks up quiet speech, more background noise.
        High value (1000-4000): Only picks up loud clear speech, filters noise.
        """
        self.recognizer.energy_threshold = int(value)
        print(f"🔊 Noise threshold set to: {int(value)}")

    def set_microphone(self, device_index):
        """Switches to a new microphone. Restarts listener if active."""
        was_listening = self.continuous_listening
        if was_listening:
            self.stop()
        self.microphone_index = device_index
        print(f"🎙️ Microphone changed to index: {device_index}")
        if was_listening:
            self.start()

    def get_microphone_list(self):
        """Returns a list of available microphone names."""
        return sr.Microphone.list_microphone_names()

    def start(self):
        """Starts continuous voice listening in the background."""
        if self.continuous_listening:
            return
        self.continuous_listening = True
        self.thread = threading.Thread(target=self._listen_loop, daemon=True)
        self.thread.start()
        print("🎙️ Speech Listener Started")

    def stop(self):
        """Stops the speech listener."""
        self.continuous_listening = False
        print("🛑 Speech Listener Stopped")

    def _listen_loop(self):
        """Continuously listens for speech and transcribes it."""
        try:
            mic = sr.Microphone(device_index=self.microphone_index)
            with mic as source:
                print("📊 Adjusting for ambient noise...")
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
                print(f"✅ Microphone ready! Threshold: {int(self.recognizer.energy_threshold)}")

                while self.continuous_listening:
                    try:
                        audio = self.recognizer.listen(source, timeout=None, phrase_time_limit=10)
                        text = self.recognizer.recognize_google(audio)
                        print(f"👂 Recognized: {text}")
                        if self.callback:
                            self.callback(text.upper())
                    except sr.UnknownValueError:
                        continue
                    except sr.RequestError as e:
                        print(f"❌ API Error: {e}")
                        break
                    except Exception as e:
                        print(f"❌ Error in listening loop: {e}")
                        continue
        except Exception as e:
            print(f"❌ Microphone error: {e}")
            self.continuous_listening = False