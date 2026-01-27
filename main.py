import tkinter as tk
from tkinter import messagebox
import cv2
import os
import pickle
import numpy as np
from PIL import Image, ImageTk
from insightface.app import FaceAnalysis

class FaceIDApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("FaceID System (CPU Optimized)")
        self.geometry("900x600")
        self.configure(bg="#1a1a1a")

        # --- OPTIMIZATION 1: Use 'buffalo_sc' (Small/CPU version) ---
        # This downloads a much smaller model (~10MB vs ~300MB)
        try:
            self.face_app = FaceAnalysis(name='buffalo_sc', providers=['CPUExecutionProvider'])
            self.face_app.prepare(ctx_id=0, det_size=(640, 640))
        except Exception as e:
            messagebox.showerror("Model Error", f"Could not load AI model: {e}")
            self.destroy()
            return

        self.db_dir = "./face_db"
        if not os.path.exists(self.db_dir):
            os.makedirs(self.db_dir)

        self.cap = cv2.VideoCapture(0)
        
        self.container = tk.Frame(self, bg="#1a1a1a")
        self.container.pack(side="top", fill="both", expand=True)
        
        self.frames = {}
        for F in (LoginPage, RegisterPage):
            page_name = F.__name__
            frame = F(parent=self.container, controller=self)
            self.frames[page_name] = frame
            frame.grid(row=0, column=0, sticky="nsew")

        self.show_frame("LoginPage")
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    def show_frame(self, page_name):
        frame = self.frames[page_name]
        frame.tkraise()

    def on_closing(self):
        self.cap.release()
        self.destroy()

class LoginPage(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#1a1a1a")
        self.controller = controller
        
        # UI Setup
        self.cam_label = tk.Label(self, bg="black")
        self.cam_label.pack(side="left", padx=20, pady=20)
        
        sidebar = tk.Frame(self, bg="#252525", width=300)
        sidebar.pack(side="right", fill="y", expand=True)
        
        tk.Label(sidebar, text="Face Login", font=("Arial", 20, "bold"), bg="#252525", fg="white").pack(pady=40)
        
        # Login Button
        tk.Button(sidebar, text="LOGIN NOW", bg="#00ff88", fg="black", font=("Arial", 12, "bold"),
                  command=self.login_action).pack(pady=20)
        
        # Register Switch
        tk.Button(sidebar, text="Register New User", bg="#252525", fg="#3498db", bd=0,
                  command=lambda: controller.show_frame("RegisterPage")).pack(pady=10)

        self.current_frame = None
        self.update_video()

    def update_video(self):
        # --- OPTIMIZATION 2: Only show video, DO NOT process AI here ---
        ret, frame = self.controller.cap.read()
        if ret:
            self.current_frame = frame
            # Convert to RGB for display
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (640, 480))
            imgtk = ImageTk.PhotoImage(image=Image.fromarray(img))
            self.cam_label.imgtk = imgtk
            self.cam_label.configure(image=imgtk)
        
        # Refresh every 30ms (approx 30 FPS)
        self.after(30, self.update_video)

    def login_action(self):
        if self.current_frame is None:
            return
        
        # ONLY run the heavy AI when button is clicked
        faces = self.controller.face_app.get(self.current_frame)
        
        if not faces:
            messagebox.showerror("Login Failed", "No face detected.")
            return

        user_embedding = faces[0].normed_embedding
        
        # Check against database
        authenticated = False
        user_name = ""
        
        for filename in os.listdir(self.controller.db_dir):
            if filename.endswith(".pkl"):
                with open(os.path.join(self.controller.db_dir, filename), "rb") as f:
                    saved_embedding = pickle.load(f)
                    
                    # Calculate similarity
                    sim = np.dot(user_embedding, saved_embedding)
                    if sim > 0.5: # Threshold for 'buffalo_sc'
                        authenticated = True
                        user_name = filename[:-4]
                        break
        
        if authenticated:
            messagebox.showinfo("Access Granted", f"Welcome, {user_name}!")
        else:
            messagebox.showerror("Access Denied", "User not recognized.")

class RegisterPage(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#1a1a1a")
        self.controller = controller
        
        tk.Label(self, text="Register User", font=("Arial", 20), bg="#1a1a1a", fg="white").pack(pady=20)
        
        self.cam_label = tk.Label(self, bg="black")
        self.cam_label.pack(pady=10)
        
        self.name_entry = tk.Entry(self, font=("Arial", 14))
        self.name_entry.pack(pady=10)
        
        tk.Button(self, text="CAPTURE FACE", bg="#e67e22", fg="white", font=("Arial", 12, "bold"),
                  command=self.register_action).pack(pady=10)
        
        tk.Button(self, text="Back", bg="#1a1a1a", fg="white", bd=0,
                  command=lambda: controller.show_frame("LoginPage")).pack()

        self.update_video()

    def update_video(self):
        ret, frame = self.controller.cap.read()
        if ret:
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (400, 300))
            imgtk = ImageTk.PhotoImage(image=Image.fromarray(img))
            self.cam_label.imgtk = imgtk
            self.cam_label.configure(image=imgtk)
        self.after(30, self.update_video)

    def register_action(self):
        name = self.name_entry.get()
        if not name:
            messagebox.showerror("Error", "Enter a name first!")
            return
            
        ret, frame = self.controller.cap.read()
        if not ret: return

        # AI Processing happens ONLY here
        faces = self.controller.face_app.get(frame)
        
        if len(faces) == 1:
            embedding = faces[0].normed_embedding
            with open(os.path.join(self.controller.db_dir, f"{name}.pkl"), "wb") as f:
                pickle.dump(embedding, f)
            messagebox.showinfo("Success", "User Registered!")
            self.controller.show_frame("LoginPage")
        else:
            messagebox.showerror("Error", "Ensure exactly one face is visible.")

if __name__ == "__main__":
    app = FaceIDApp()
    app.mainloop()