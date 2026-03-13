import customtkinter as ctk
from PIL import Image, ImageTk
import cv2
import time
import math
import os
import tkinter as tk

import sys

def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, relative_path)

class ModernUIManager:
    def __init__(self, root, on_clear, on_toggle_voice, on_exit, on_select_suggestion):
        self.root = root
        self.root.title("TwoSign - Two way communicator")
        try:
            icon_path = resource_path(os.path.join("app", "assests", "app_logo.ico"))
            self.root.iconbitmap(icon_path)
        except Exception as e:
            print(f"Error setting window icon: {e}")
        self.root.geometry("1500x940")
        self.root.state("zoomed")  # Always open maximized (Windows fullscreen)
        
        # Callbacks
        self.on_select_suggestion = on_select_suggestion
        
        # UI Theme & Colors
        self.bg_color = "#050505"
        self.card_color = "#0D0D0D"
        self.box_color = "#161616"
        self.accent_green = "#10B981" 
        self.accent_blue = "#3B82F6"  
        self.text_dim = "#333333"
        self.text_white = "#F8FAFC"
        self.glow_active = False
        self.glow_color = self.accent_green
        
        self.root.configure(fg_color=self.bg_color)
        
        # State Tracking
        self.current_state = "IDLE" 
        self.mic_scale = 1.0
        self.last_shake_time = 0
        
        # Header Section
        self.header = ctk.CTkFrame(self.root, fg_color="transparent")
        self.header.pack(fill="x", padx=40, pady=(15, 0))
        ctk.CTkLabel(self.header, text="TWO WAY COMMUNICATOR", font=("Inter", 12, "bold"), text_color="#444").pack(side="left")
        self.lbl_status_badge = ctk.CTkLabel(self.header, text="IDLE", font=("Inter", 10, "bold"), fg_color="#1A1A1A", corner_radius=5, padx=8, pady=2, text_color="#666")
        self.lbl_status_badge.pack(side="left", padx=15)

        # Main Navigation Layout
        self.main_layout = ctk.CTkFrame(self.root, fg_color="transparent")
        self.main_layout.pack(fill="both", expand=True, padx=30, pady=10)
        
        self.main_layout.grid_columnconfigure(0, weight=2)
        self.main_layout.grid_columnconfigure(1, weight=3)
        self.main_layout.grid_columnconfigure(2, weight=2)
        self.main_layout.grid_rowconfigure(0, weight=1)

        self.setup_left_col()
        self.setup_middle_col()
        self.setup_right_col(on_clear, on_toggle_voice, on_exit)

    def setup_left_col(self):
        """Signer sidebar with video feed and recognition HUD"""
        self.left_col = ctk.CTkFrame(self.main_layout, fg_color="transparent")
        self.left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 15))
        self.left_col.grid_rowconfigure(1, weight=1)
        
        # Video Display
        self.cam_card = ctk.CTkFrame(self.left_col, fg_color=self.card_color, corner_radius=15, border_width=1, border_color="#262626")
        self.cam_card.pack(fill="x", pady=(0, 10))
        self.video_label = ctk.CTkLabel(self.cam_card, text="", width=500, height=375)
        self.video_label.pack(padx=2, pady=2)
        
        self.lbl_detection = ctk.CTkLabel(self.left_col, text="NO HAND DETECTED", font=("Inter", 11, "bold"), text_color="#444")
        self.lbl_detection.pack(pady=5)
        
        # Recognition HUD
        self.hud_card = ctk.CTkFrame(self.left_col, fg_color=self.box_color, corner_radius=12, border_width=1, border_color="#333")
        self.hud_card.pack(fill="x", pady=5, padx=20)
        
        ctk.CTkLabel(self.hud_card, text="LIVE RECOGNITION", font=("Inter", 10, "bold"), text_color="#555").pack(pady=(8, 0))
        self.lbl_letter = ctk.CTkLabel(self.hud_card, text="-", font=("Inter", 64, "bold"), text_color=self.accent_green)
        self.lbl_letter.pack(pady=0)
        self.lbl_conf = ctk.CTkLabel(self.hud_card, text="0.0%", font=("Inter", 12), text_color="#666")
        self.lbl_conf.pack(pady=(0, 10))

        self.progress_bar = ctk.CTkProgressBar(self.left_col, height=4, fg_color="#1A1A1A", progress_color=self.accent_green)
        self.progress_bar.set(0)
        self.progress_bar.pack(fill="x", pady=10)
        
        # Predictive Suggestions (Clickable)
        self.sugg_container = ctk.CTkFrame(self.left_col, fg_color="transparent")
        self.sugg_container.pack(fill="x", pady=5)
        self.sugg_btns = []
        for i in range(5):
            btn = ctk.CTkButton(self.sugg_container, text="", width=70, height=35, fg_color=self.box_color, 
                                corner_radius=8, font=("Inter", 12), text_color="#AAA",
                                command=lambda idx=i: self.on_select_suggestion(idx))
            btn.pack(side="left", padx=2, expand=True)
            self.sugg_btns.append(btn)
            
        # The extra history box here was removed to avoid redundancy with the central stream

    def setup_middle_col(self):
        """Central dashboard for main captions and conversation stream"""
        self.mid_col = ctk.CTkFrame(self.main_layout, fg_color=self.box_color, corner_radius=25, border_width=1, border_color="#262626")
        self.mid_col.grid(row=0, column=1, sticky="nsew", padx=15)
        self.mid_col.grid_rowconfigure(0, weight=4)
        self.mid_col.grid_rowconfigure(1, weight=5)
        self.mid_col.grid_columnconfigure(0, weight=1)
        
        self.hero_frame = ctk.CTkFrame(self.mid_col, fg_color="transparent")
        self.hero_frame.grid(row=0, column=0, sticky="nsew", pady=(40, 0))
        
        self.caption_inner = ctk.CTkFrame(self.hero_frame, fg_color="transparent")
        self.caption_inner.place(relx=0.5, rely=0.5, anchor="center", relwidth=0.9)
        
        self.lbl_prev = ctk.CTkLabel(self.caption_inner, text="", font=("Inter", 24), text_color="#222", wraplength=500)
        self.lbl_prev.pack(pady=5)
        self.lbl_main = ctk.CTkLabel(self.caption_inner, text="", font=("Inter", 56, "bold"), text_color=self.text_white, wraplength=550)
        self.lbl_main.pack(pady=5)
        
        # Voice Waveform Visualization
        self.center_wave_frame = ctk.CTkFrame(self.caption_inner, fg_color="transparent", height=60)
        self.center_wave_frame.pack(fill="x", padx=60, pady=10)
        self.wave_bars = []
        for i in range(25):
            bar = ctk.CTkFrame(self.center_wave_frame, fg_color=self.accent_blue, width=4, corner_radius=2)
            bar.pack(side="left", padx=2, expand=True)
            self.wave_bars.append(bar)
        self.center_wave_frame.pack_forget()
        
        self.lbl_hint = ctk.CTkLabel(self.caption_inner, text="System Idle...", font=("Inter", 16, "italic"), text_color="#333")
        self.lbl_hint.pack(pady=10)

        # Unified Conversation Log
        self.history_frame = ctk.CTkFrame(self.mid_col, fg_color="transparent")
        self.history_frame.grid(row=1, column=0, sticky="nsew", padx=25, pady=(0, 25))
        ctk.CTkLabel(self.history_frame, text="CONVERSATION STREAM", font=("Inter", 10, "bold"), text_color="#444").pack(pady=(0, 10))
        self.chat_history = ctk.CTkTextbox(self.history_frame, fg_color="#080808", corner_radius=20, border_width=1, border_color="#262626",
                                          font=("Inter", 14), text_color="#EEE")
        self.chat_history.pack(fill="both", expand=True)
        self.chat_history.configure(state="disabled")
        
        ctk.CTkLabel(self.mid_col, text="TWO WAY COMMUNICATOR", font=("Inter", 11, "bold"), text_color="#444").place(relx=0.5, y=30, anchor="center")

    def setup_right_col(self, on_clear, on_toggle_voice, on_exit):
        """Speaker sidebar with microphone, history and controls"""
        self.right_col = ctk.CTkFrame(self.main_layout, fg_color="transparent")
        self.right_col.grid(row=0, column=2, sticky="nsew", padx=(15, 0))
        self.right_col.grid_rowconfigure(0, weight=1)
        self.right_col.grid_rowconfigure(1, weight=0)
        self.right_col.grid_rowconfigure(2, weight=0)
        self.right_col.grid_rowconfigure(3, weight=1)
        self.right_col.grid_rowconfigure(4, weight=0)
        
        # Interactive Mic Area
        self.mic_container = ctk.CTkFrame(self.right_col, fg_color="transparent", width=350, height=350)
        self.mic_container.grid(row=1, column=0, pady=(20, 0))
        self.mic_container.grid_propagate(False)

        self.aura_canvas = tk.Canvas(self.mic_container, bg=self.bg_color, highlightthickness=0, bd=0)
        self.aura_canvas.place(relx=0, rely=0, relwidth=1, relheight=1)
        self.aura_color = self.accent_blue

        self.mic_outer = ctk.CTkFrame(self.mic_container, fg_color="#111", corner_radius=110, width=220, height=220, border_width=1, border_color="#222")
        self.mic_outer.place(relx=0.5, rely=0.5, anchor="center")
        self.mic_outer.pack_propagate(False)
        
        self.mic_inner = ctk.CTkFrame(self.mic_outer, fg_color="#1A1A1A", corner_radius=90, width=150, height=150)
        self.mic_inner.place(relx=0.5, rely=0.5, anchor="center")
        
        try:
            image_path = resource_path(os.path.join("app", "assests", "mic.png"))
            self.mic_image = ctk.CTkImage(light_image=Image.open(image_path),
                                          dark_image=Image.open(image_path),
                                          size=(120, 120))
            self.lbl_mic_icon = ctk.CTkLabel(self.mic_inner, text="", image=self.mic_image)
        except Exception as e:
            print(f"Error loading mic image: {e}")
            self.lbl_mic_icon = ctk.CTkLabel(self.mic_inner, text="🎙️", font=("Inter", 70))
        self.lbl_mic_icon.place(relx=0.5, rely=0.5, anchor="center")
        
        self.lbl_voice_info = ctk.CTkLabel(self.right_col, text="MIC INACTIVE", font=("Inter", 11, "bold"), text_color="#444")
        self.lbl_voice_info.grid(row=2, column=0, pady=5)
        
        # The extra history box here was removed to avoid redundancy with the central stream

        self.setup_pill_controls(self.right_col, on_clear, on_toggle_voice, on_exit)

    def setup_pill_controls(self, parent, on_clear, on_toggle_voice, on_exit):
        """Action bar for system controls"""
        self.controls = ctk.CTkFrame(parent, fg_color="#121212", corner_radius=25, border_width=1, border_color="#262626")
        self.controls.grid(row=4, column=0, sticky="ew", pady=10)

        self.btn_mic = ctk.CTkButton(self.controls, text="START LISTENING", height=50, corner_radius=20,
                                     fg_color="#222", hover_color="#333", font=("Inter", 12, "bold"), command=on_toggle_voice)
        self.btn_mic.pack(fill="x", padx=10, pady=(15, 5))

        btn_row = ctk.CTkFrame(self.controls, fg_color="transparent")
        btn_row.pack(fill="x", padx=10, pady=(0, 10))
        self.btn_clear = ctk.CTkButton(btn_row, text="🗑️", width=60, height=50, corner_radius=20,
                                       fg_color="#222", hover_color="#EF4444", font=("Inter", 18), command=on_clear)
        self.btn_clear.pack(side="left", padx=(0, 5))
        self.btn_settings = ctk.CTkButton(btn_row, text="⚙️", width=60, height=50, corner_radius=20,
                                          fg_color="#222", hover_color="#333", font=("Inter", 18),
                                          command=self.open_settings)
        self.btn_settings.pack(side="left", padx=(0, 5))
        self.btn_exit = ctk.CTkButton(btn_row, text="EXIT", height=50, corner_radius=20,
                                      fg_color="transparent", border_width=1, border_color="#333",
                                      font=("Inter", 12, "bold"), command=on_exit)
        self.btn_exit.pack(side="left", fill="x", expand=True)

        # Settings callbacks (set by main after init)
        self.on_camera_change = None
        self.on_noise_change = None
        self.camera_names = ["Camera 0"]
        self.mic_names = ["Default Microphone"]

    def open_settings(self):
        """Opens the Settings panel as a floating window."""
        win = ctk.CTkToplevel(self.root)
        win.title("TwoSign Settings")
        win.geometry("420x380")
        win.resizable(False, False)
        win.configure(fg_color="#0D0D0D")
        win.grab_set()  # Keep focus on settings

        ctk.CTkLabel(win, text="⚙️  SETTINGS", font=("Inter", 14, "bold"), text_color="#888").pack(pady=(20, 15))

        # --- Camera Section ---
        cam_frame = ctk.CTkFrame(win, fg_color="#161616", corner_radius=12)
        cam_frame.pack(fill="x", padx=20, pady=(0, 10))
        ctk.CTkLabel(cam_frame, text="📷  CAMERA", font=("Inter", 11, "bold"), text_color="#555").pack(anchor="w", padx=15, pady=(12, 4))
        cam_var = tk.StringVar(value=self.camera_names[0])
        cam_menu = ctk.CTkOptionMenu(cam_frame, values=self.camera_names, variable=cam_var,
                                     fg_color="#222", button_color="#333", font=("Inter", 12),
                                     command=lambda val: self.on_camera_change(self.camera_names.index(val)) if self.on_camera_change else None)
        cam_menu.pack(fill="x", padx=15, pady=(0, 12))

        # --- Noise Filter Section ---
        noise_frame = ctk.CTkFrame(win, fg_color="#161616", corner_radius=12)
        noise_frame.pack(fill="x", padx=20, pady=(0, 10))
        ctk.CTkLabel(noise_frame, text="🎙️  NOISE FILTER LEVEL", font=("Inter", 11, "bold"), text_color="#555").pack(anchor="w", padx=15, pady=(12, 4))

        noise_row = ctk.CTkFrame(noise_frame, fg_color="transparent")
        noise_row.pack(fill="x", padx=15, pady=(0, 5))
        noise_label = ctk.CTkLabel(noise_row, text="300", font=("Inter", 12), text_color="#AAA", width=40)
        noise_label.pack(side="right")

        def on_noise_slide(val):
            noise_label.configure(text=str(int(val)))
            if self.on_noise_change:
                self.on_noise_change(val)

        noise_slider = ctk.CTkSlider(noise_row, from_=100, to=4000, number_of_steps=40,
                                     fg_color="#333", progress_color=self.accent_blue,
                                     command=on_noise_slide)
        noise_slider.set(300)
        noise_slider.pack(side="left", fill="x", expand=True, padx=(0, 10))

        hint_row = ctk.CTkFrame(noise_frame, fg_color="transparent")
        hint_row.pack(fill="x", padx=15, pady=(0, 12))
        ctk.CTkLabel(hint_row, text="Low (quiet room)", font=("Inter", 10), text_color="#444").pack(side="left")
        ctk.CTkLabel(hint_row, text="High (noisy place)", font=("Inter", 10), text_color="#444").pack(side="right")

        ctk.CTkButton(win, text="CLOSE", height=45, corner_radius=15,
                      fg_color="#3B82F6", hover_color="#2563EB", font=("Inter", 12, "bold"),
                      command=win.destroy).pack(fill="x", padx=20, pady=15)

    def set_state(self, state, detection_msg=""):
        """Updates internal UI state and badges"""
        self.current_state = state
        self.lbl_status_badge.configure(text=state)
        self.lbl_status_badge.configure(fg_color="#1A1A1A", text_color="#666")
        self.mic_outer.configure(border_color="#222", border_width=1)
        
        if state == "IDLE":
            self.lbl_hint.pack(pady=10)
            self.lbl_detection.configure(text=detection_msg if detection_msg else "NO HAND DETECTED", text_color="#444")
            self.lbl_letter.configure(text="-")
            self.lbl_conf.configure(text="0.0%")
            self.center_wave_frame.pack_forget()
            self.aura_canvas.delete("all")
        elif state == "LISTENING":
            self.lbl_hint.pack_forget()
            self.lbl_status_badge.configure(fg_color=self.accent_blue, text_color="white")
            self.btn_mic.configure(text="STOP LISTENING", fg_color="#EF4444")
            self.lbl_voice_info.configure(text="MIC ACTIVE", text_color=self.accent_blue)
            self.center_wave_frame.pack(fill="x", padx=60, pady=10)
            self.aura_color = self.accent_blue
        elif state == "SIGNING":
            self.lbl_hint.pack_forget()
            self.lbl_status_badge.configure(fg_color=self.accent_green, text_color="white")
            self.lbl_detection.configure(text=detection_msg, text_color=self.accent_green)
            self.center_wave_frame.pack_forget()
            self.aura_color = "#D946EF"  # Purple aura for Signer
        elif state == "SPEAKING":
            self.lbl_hint.pack_forget()
            self.aura_color = "#D946EF"

        if state not in ["LISTENING", "IDLE"]:
            self.draw_aura(0.15)
             
        if state != "LISTENING":
            self.btn_mic.configure(text="START LISTENING", fg_color="#222")
            self.lbl_voice_info.configure(text="MIC INACTIVE", text_color="#444")

    def animate_mic(self, energy):
        """Reactively scales the microphone icon based on audio energy"""
        scale = 1.0 + (energy * 0.4)
        glow_size = int(energy * 6)
        self.mic_outer.configure(width=220*scale, height=220*scale, border_width=glow_size, border_color=self.accent_blue)
        self.update_waveform(energy)
        self.draw_aura(energy)

    def draw_aura(self, energy):
        """Renders organic, liquid AI assistant waves around the microphone"""
        self.aura_canvas.delete("aura")
        w = self.aura_canvas.winfo_width()
        h = self.aura_canvas.winfo_height()
        if w < 10: return
        
        cx, cy = w // 2, h // 2
        t = time.time()
        
        # Ambient core glow pulse
        glow_r = 120 + (energy * 40)
        self.aura_canvas.create_oval(cx - glow_r, cy - glow_r, cx + glow_r, cy + glow_r,
                                     outline=self.aura_color, width=1, tags="aura", dash=(2, 4))

        # Layered Silk Waves (Harmonic Summation)
        for i in range(4):
            points = []
            base_radius = 120 + (i * 15) + (energy * 50)
            segments = 60
            line_width = 3 - (i * 0.5)
            
            for j in range(segments + 1):
                angle = (j / segments) * 2 * math.pi
                w1 = math.sin(angle * (3 + i) + t * 4) * (5 + energy * 10)
                w2 = math.sin(angle * 2 - t * 2) * (10 + energy * 20)
                w3 = math.cos(angle * 5 + t * 3) * (3)
                r = base_radius + w1 + w2 + w3
                px = cx + math.cos(angle) * r
                py = cy + math.sin(angle) * r
                points.extend([px, py])
            
            self.aura_canvas.create_line(points, fill=self.aura_color, width=line_width, smooth=True, 
                                         tags="aura", dash=(20, 10) if i == 3 else None, capstyle="round")

        # Stardust energy particles
        for p in range(12):
            p_angle = (t * (0.5 + p*0.1)) + (p * math.pi / 6)
            p_dist = 140 + (p * 5) + (energy * 40 * math.sin(t + p))
            px = cx + math.cos(p_angle) * p_dist
            py = cy + math.sin(p_angle) * p_dist
            size = 1 + (p % 3)
            self.aura_canvas.create_oval(px-size, py-size, px+size, py+size, fill=self.aura_color, outline="", tags="aura")

    def update_waveform(self, energy):
        """Animates individual bars in the central waveform"""
        import random
        for bar in self.wave_bars:
            h = 5 + (energy * 60 * random.uniform(0.5, 1.5))
            bar.configure(height=min(h, 60))

    def update_captions(self, main_text, prev_text, source):
        """Syncs the hero captions with dynamic font sizing and pulse effects"""
        primary_color = self.accent_green if source == "SIGN" else self.accent_blue
        ghost_color = "#032F23" if source == "SIGN" else "#172554"
        
        char_count = len(main_text)
        if char_count < 10: font_size = 64
        elif char_count < 20: font_size = 52
        elif char_count < 35: font_size = 40
        else: font_size = 30
            
        self.lbl_main.configure(text=main_text, text_color=primary_color, font=("Inter", font_size, "bold"))
        self.lbl_prev.configure(text=prev_text, text_color=ghost_color)

        # Subtle dynamic pulse for active text
        if main_text:
            t = time.time()
            if int(t * 4) % 2 == 0:
                self.lbl_main.configure(padx=2)
            else:
                self.lbl_main.configure(padx=0)

    def update_sidebar_logic(self, sign_session, voice_session, suggestions):
        """Updates all history boxes and predictive suggestions"""
        # 1. Conversation Stream with Update Flash
        old_content = self.chat_history.get("1.0", "end").strip()
        new_stream = ""
        if sign_session.strip(): new_stream += f"--- SIGNER LOG ---\n{sign_session.strip()}\n\n"
        if voice_session.strip(): new_stream += f"--- SPEAKER LOG ---\n{voice_session.strip()}\n"
        
        if new_stream.strip() != old_content:
            self.chat_history.configure(state="normal")
            self.chat_history.delete("1.0", "end")
            self.chat_history.insert("1.0", new_stream)
            self.chat_history.see("end")
            self.chat_history.configure(state="disabled")
            
            # Subtle border animation to indicate new entry
            flash_color = self.accent_blue if voice_session else self.accent_green
            self.chat_history.configure(border_color=flash_color)
            self.root.after(300, lambda: self.chat_history.configure(border_color="#262626"))

        # 2. Main History (No longer updating side boxes as they were removed)
        # 3. Suggestions Update
        for i, word in enumerate(suggestions[:5]):
            display_text = f"{i+1}. {word}"
            self.sugg_btns[i].configure(text=display_text)
            self.sugg_btns[i].pack(side="left", padx=2, expand=True)
        for i in range(len(suggestions), 5):
            self.sugg_btns[i].pack_forget()

    def update_video(self, frame, letter="-", conf=0.0):
        """Handles camera frame processing and overlay display"""
        if letter and letter != "-":
            self.lbl_letter.configure(text=letter)
            self.lbl_conf.configure(text=f"{int(conf*100)}% Match")
            h, w = frame.shape[:2]
            cv2.putText(frame, letter, (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        img = img.resize((500, 375)) 
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

    def set_progress(self, val):
        """Updates progress bar and adds a pulse effect to the top suggestion"""
        # Set progress value
        self.progress_bar.set(val)
        
        # Dynamic color: starts dim, turns bright green as it triggers
        if val > 0.8:
            self.progress_bar.configure(progress_color="#10B981") # Bright Green
            if len(self.sugg_btns) > 0:
                self.sugg_btns[0].configure(border_width=2, border_color="#10B981")
        elif val > 0.1:
            self.progress_bar.configure(progress_color="#064E3B") # Dark Green
            if len(self.sugg_btns) > 0:
                self.sugg_btns[0].configure(border_width=0)
        else:
            if len(self.sugg_btns) > 0:
                self.sugg_btns[0].configure(border_width=0)

    def shake_captions(self):
        """Briefly turns captions red to indicate a clear action"""
        self.lbl_main.configure(text_color="#EF4444")
        self.root.after(100, lambda: self.lbl_main.configure(text_color=self.text_white))

