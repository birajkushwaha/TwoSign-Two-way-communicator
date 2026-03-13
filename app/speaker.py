import win32com.client
import threading
import queue
import time

class Speaker:
    def __init__(self, rate=1, volume=100):
        """Initializes a background TTS worker thread using SAPI5"""
        self.rate = rate
        self.volume = volume
        self.queue = queue.Queue()
        
        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()

    def _worker(self):
        """Dedicated thread that processes the speech queue using win32com"""
        print("🔊 Speaker (Direct SAPI5) initialized...")
        try:
            speaker = win32com.client.Dispatch("SAPI.SpVoice")
            speaker.Rate = self.rate
            speaker.Volume = self.volume

            while True:
                target_text = self.queue.get()
                if target_text is None: 
                    break 
                
                print(f"🤟 Signer (Voice): {target_text}")
                
                # Speak method: 1 = Async, 0 = Sync. We use Sync because we are in a bg thread.
                speaker.Speak(target_text)
                
                self.queue.task_done()
                time.sleep(0.05)
        except Exception as e:
            print(f"❌ Direct SAPI Error: {e}")

    def speak(self, text):
        if not text: return
        self.queue.put(text)

    def stop(self):
        """Signals the worker thread to terminate"""
        self.queue.put(None)