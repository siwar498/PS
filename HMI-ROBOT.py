import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import csv
from datetime import datetime
import os
import json
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import threading
import time
import sys

# --- Détection automatique GPIO ---
try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    GPIO_AVAILABLE = False

try:
    import serial
    SERIAL_AVAILABLE = True
except ImportError:
    serial = None
    SERIAL_AVAILABLE = False


class MotorBridge:
    """Simple serial bridge to the Arduino motor controller."""

    def __init__(self, port, baudrate=115200, timeout=0.2):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.serial = serial.Serial(port=port, baudrate=baudrate, timeout=timeout)

    def send_command(self, payload):
        if not self.serial or not self.serial.is_open:
            return False
        try:
            data = json.dumps(payload).encode("utf-8") + b"\n"
            self.serial.write(data)
            return True
        except Exception as exc:
            print(f"[MotorBridge] send failed: {exc}")
            return False

    def close(self):
        try:
            if self.serial and self.serial.is_open:
                self.serial.close()
        except Exception:
            pass

class VisionHMI:
    def __init__(self, root):
        self.root = root
        self.root.title("Robot de Surveillance-HMI")
        self.root.geometry("1280x720")
        self.root.minsize(1024, 600)
        self.root.configure(bg="#e6e6e6")
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        # Initialize camera
        self.cap = cv2.VideoCapture(1)
        self.use_static_image = False
        self.static_image = None
        self.init_camera()

        # Modes
        self.mode = tk.StringVar(value="Mode Réglage")
        self.mode.trace("w", self.update_mode)

        # ROI management
        self.rois = []
        self.selected_roi = None
        self.drawing = False
        self.resizing = False
        self.moving = False
        self.rotating = False
        self.drawing_mask = False
        self.ix, self.iy = -1, -1
        self.roi_id = 0
        self.hovered_roi = None
        self.snap_to_grid = tk.BooleanVar(value=False)
        self.roi_shape = tk.StringVar(value="rectangle")

        # Surveillance parameters (simplified)
        self.params = {
            "gpio_trigger_pin": tk.IntVar(value=-1),
            "yolo_confidence": tk.DoubleVar(value=0.5),
            "face_scale_factor": tk.DoubleVar(value=1.1),
            "face_min_neighbors": tk.IntVar(value=5),  # Déjà IntVar - parfait !
        }

        # Surveillance features only
        self.surveillance_features = {
            "YOLO Person Detection": tk.BooleanVar(value=True),
            "Face Detection": tk.BooleanVar(value=False),
            "Motion Detection": tk.BooleanVar(value=False),
        }

        # Surveillance cycle (simplified)
        self.cycle_state = "Idle"
        self.cycle_results = {}

        # GPIO simulation
        self.gpio_trigger_active = False
        self.gpio_thread = None

        # Logging
        self.log_file = "inspection_log.csv"
        self.init_log()

        # YOLO integration (must exist before GUI uses it)
        self.yolo_enabled = tk.BooleanVar(value=False)
        self.yolo_model = None
        # Face detection (Haar) toggle and classifier
        self.face_enabled = tk.BooleanVar(value=False)
        self.face_cascade = None
        
        # Surveillance features
        self.surveillance_mode = tk.BooleanVar(value=False)
        self.motion_detection = tk.BooleanVar(value=False)
        self.alert_threshold = tk.DoubleVar(value=0.5)
        self.last_detection_time = None
        self.detection_count = 0
        self.current_detections = 0  # Détections actuelles dans la frame
        self.behavior_flags = {
            "detect_all_objects": tk.BooleanVar(value=True),
            "smart_obstacle_mode": tk.BooleanVar(value=True),
        }
        self.detect_all_objects = self.behavior_flags["detect_all_objects"]
        self.smart_obstacle_mode = self.behavior_flags["smart_obstacle_mode"]
        self.current_detection_summary = {"human": 0, "obstacle": 0}
        self.human_class_ids = {0}  # YOLO class 0 = person
        self.serial_port = "COM3" if sys.platform.startswith("win") else "/dev/ttyUSB0"
        self.motor_bridge = None
        self.last_turn_direction = "left"
        self.buzzer_enabled = tk.BooleanVar(value=True)
        self.human_avoidance_stop_duration = 3.0  # Durée d'arrêt en secondes lors de détection humaine
        self.human_avoidance_turn_duration = 1200  # Durée du virage en ms pour éviter un humain
        self.is_avoiding_human = False  # Flag pour éviter les multiples déclenchements

        # --- Mode simulation GPIO ---
        self.gpio_simulation = not GPIO_AVAILABLE
        # Setup GPIO réel si disponible
        if GPIO_AVAILABLE:
            self.setup_real_gpio()
        # Setup GUI (doit être après l'init de gpio_simulation)
        self.setup_gui()
        self.load_settings()
        # Start video feed
        self.update_video()
        # Start GPIO simulation (if pin set)
        self.start_gpio_simulation()

        self.last_live_blob_results = None
        self.motor_bridge = self.init_motor_bridge()

    def init_camera(self):
        try:
            # Essaye automatiquement les index de caméra 0 à 3
            found = False
            for idx in range(4):
                cap = cv2.VideoCapture(idx)
                if cap.isOpened():
                    self.cap = cap
                    found = True
                    self.show_toast(f"Caméra détectée sur l'index {idx}")
                    break
                else:
                    cap.release()
            if not found:
                raise Exception("Aucune caméra disponible")
        except Exception:
            messagebox.showinfo("Info", "Camera unavailable. Using static image.")
            self.use_static_image = True
            self.static_image = cv2.imread("sample_image.jpg")
            if self.static_image is None:
                messagebox.showerror("Error", "No sample image found.")
                self.root.quit()

    def ensure_yolo_loaded(self):
        try:
            if self.yolo_model is None:
                # Optimisé pour Raspberry Pi 4 (4GB) - modèle plus léger
                from ultralytics import YOLO
                self.yolo_model = YOLO("yolov8n.pt")  # nano = plus rapide sur Pi
                # Configuration optimisée pour Pi 4 - Performance maximale
                self.yolo_model.overrides['imgsz'] = 320  # Résolution encore plus réduite
                self.yolo_model.overrides['device'] = 'cpu'  # Force CPU sur Pi
                self.yolo_model.overrides['half'] = False  # Pas de half precision sur CPU
                self.yolo_model.overrides['verbose'] = False  # Pas de logs
        except Exception as e:
            messagebox.showerror("YOLO", f"Erreur de chargement modèle: {e}")
            self.yolo_enabled.set(False)

    def ensure_haar_loaded(self):
        try:
            if self.face_cascade is None:
                haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                self.face_cascade = cv2.CascadeClassifier(haar_path)
                if self.face_cascade.empty():
                    raise Exception("Haar model not found")
        except Exception as e:
            messagebox.showerror("Face", f"Erreur de chargement Haar: {e}")
            self.face_enabled.set(False)

    def setup_real_gpio(self):
        """Setup GPIO réel pour Raspberry Pi"""
        try:
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)
            # Configuration des pins pour robot de surveillance
            self.led_pins = {
                'ok': 18,    # LED verte pour OK
                'ng': 19,    # LED rouge pour NG  
                'alert': 20  # LED bleue pour alerte
            }
            # Buzzer pour alarme sonore (relié à un GPIO avec transistor si besoin)
            self.buzzer_pin = 21

            # Configuration des pins en sortie
            for pin in self.led_pins.values():
                GPIO.setup(pin, GPIO.OUT)
                GPIO.output(pin, GPIO.LOW)
            GPIO.setup(self.buzzer_pin, GPIO.OUT)
            GPIO.output(self.buzzer_pin, GPIO.LOW)
            self.show_toast("GPIO réel configuré pour Raspberry Pi")
        except Exception as e:
            self.show_toast(f"Erreur GPIO: {e}")

    def handle_surveillance_alert(self, confidence):
        """Gère les alertes de surveillance"""
        current_time = time.time()
        
        # Éviter les alertes répétitives (cooldown de 5 secondes)
        if self.last_detection_time and (current_time - self.last_detection_time) < 5:
            return
        
        # Éviter les multiples déclenchements simultanés
        if self.is_avoiding_human:
            return
            
        self.last_detection_time = current_time
        self.detection_count += 1
        self.is_avoiding_human = True
        
        # Log de l'alerte
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        alert_msg = f"SURVEILLANCE ALERT #{self.detection_count} - Person detected (conf: {confidence:.2f})"
        
        # Sauvegarder dans le log
        try:
            with open(self.log_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([timestamp, "SURVEILLANCE", "Person Detection", "ALERT", f"Confidence: {confidence:.2f}"])
        except Exception as e:
            print(f"Erreur log: {e}")
        
        # Alerte visuelle
        self.show_toast(alert_msg, duration=5000)
        
        # Contrôle LED sur Raspberry Pi
        if GPIO_AVAILABLE and hasattr(self, 'led_pins'):
            try:
                GPIO.output(self.led_pins['alert'], GPIO.HIGH)
                self.root.after(2000, lambda: GPIO.output(self.led_pins['alert'], GPIO.LOW))
            except Exception as e:
                print(f"Erreur LED: {e}")
        
        # Alarme sonore
        self.play_buzzer_pattern("human")
        
        # Déclencher la séquence d'évitement d'humain
        self.avoid_human(confidence)

    def init_motor_bridge(self):
        """Initialise la liaison série avec l'Arduino moteur."""
        if not SERIAL_AVAILABLE:
            self.show_toast("pyserial indisponible - commandes moteur désactivées")
            return None

        try:
            bridge = MotorBridge(self.serial_port)
            self.show_toast(f"Pont moteur connecté ({self.serial_port})")
            return bridge
        except Exception as exc:
            self.show_toast(f"Pont moteur indisponible: {exc}")
            return None

    def play_buzzer_pattern(self, pattern: str = "obstacle"):
        """Joue un motif sonore simple sur le buzzer."""
        if not GPIO_AVAILABLE or not hasattr(self, "buzzer_pin"):
            return
        # Permettre à l'utilisateur de couper le buzzer via l'UI
        if hasattr(self, "buzzer_enabled") and not self.buzzer_enabled.get():
            return

        def beep(duration_ms):
            try:
                GPIO.output(self.buzzer_pin, GPIO.HIGH)
                time.sleep(duration_ms / 1000.0)
                GPIO.output(self.buzzer_pin, GPIO.LOW)
            except Exception:
                pass

        if pattern == "human":
            # Un bip long pour présence humaine
            threading.Thread(target=beep, args=(400,), daemon=True).start()
        else:
            # Deux bips courts pour obstacle
            def double_beep():
                beep(150)
                time.sleep(0.1)
                beep(150)
            threading.Thread(target=double_beep, daemon=True).start()

    def send_drive_command(self, action, **kwargs):
        if not self.motor_bridge:
            return False
        payload = {"action": action, **kwargs}
        success = self.motor_bridge.send_command(payload)
        if not success:
            self.show_toast("Commande moteur échouée")
        return success

    def stop_robot(self, reason="safety"):
        """Stop immédiat."""
        if self.send_drive_command("stop", reason=reason):
            self.status_var.set(f"Arrêt d'urgence ({reason})")

    def resume_navigation(self):
        if self.send_drive_command("resume"):
            self.status_var.set("Navigation nominale")

    def avoid_human(self, confidence):
        """Gère l'évitement d'un être humain : arrêt, calcul, changement de direction, reprise."""
        # Étape 1: Arrêt immédiat du robot
        self.stop_robot(reason="human_detected")
        self.status_var.set(f"⚠️ Humain détecté - Arrêt et calcul navigation...")
        
        # Étape 2: Attendre quelques secondes (durée configurable)
        stop_duration_ms = int(self.human_avoidance_stop_duration * 1000)
        
        def calculate_and_avoid():
            """Calcule la nouvelle trajectoire et change de direction."""
            # Étape 3: Calcul de la direction d'évitement
            # Alternance gauche/droite pour éviter l'humain
            turn_direction = self.last_turn_direction
            self.last_turn_direction = "right" if turn_direction == "left" else "left"
            
            # Log du calcul de navigation
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            try:
                with open(self.log_file, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([timestamp, "NAVIGATION", "Human Avoidance", "CALC", f"Direction: {turn_direction}"])
            except Exception as e:
                print(f"Erreur log navigation: {e}")
            
            # Étape 4: Changement de direction
            self.status_var.set(f"🔄 Calcul terminé → Virage {turn_direction} pour éviter l'humain")
            
            if self.send_drive_command(
                "avoid",
                label="human",
                turn=turn_direction,
                duration=self.human_avoidance_turn_duration,
            ):
                self.show_toast(f"Changement de direction: {turn_direction}", duration=2000)
                
                # Étape 5: Reprendre la navigation après le virage
                def resume_after_turn():
                    self.resume_navigation()
                    self.is_avoiding_human = False  # Réinitialiser le flag
                    self.status_var.set("✅ Navigation reprise - Trajectoire mise à jour")
                
                # Attendre la fin du virage + petit délai avant de reprendre
                self.root.after(self.human_avoidance_turn_duration + 500, resume_after_turn)
            else:
                # Si la commande échoue, réinitialiser quand même le flag après un délai
                self.root.after(2000, lambda: setattr(self, 'is_avoiding_human', False))
        
        # Programmer le calcul et l'évitement après la période d'arrêt
        self.root.after(stop_duration_ms, calculate_and_avoid)

    def avoid_obstacle(self, label, duration_ms=800):
        """Demande au contrôleur de contourner l'obstacle."""
        turn_direction = self.last_turn_direction
        self.last_turn_direction = "right" if turn_direction == "left" else "left"
        if self.send_drive_command(
            "avoid",
            label=label,
            turn=turn_direction,
            duration=duration_ms,
        ):
            self.status_var.set(f"Avoid {label} → {turn_direction}")
            self.root.after(duration_ms + 500, self.resume_navigation)

    def handle_obstacle_detection(self, label, confidence):
        """Centralise le comportement lorsqu'un obstacle non humain est détecté."""
        if not self.smart_obstacle_mode.get():
            return

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        detail = f"Obstacle {label} (conf: {confidence:.2f})"

        try:
            with open(self.log_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([timestamp, "SMART_ROUTING", "Obstacle", "INFO", detail])
        except Exception as e:
            print(f"Erreur log obstacle: {e}")

        # Retour d'information utilisateur
        self.show_toast(f"⚠️ Obstacle détecté: {label}", duration=2500)

        # Si besoin, ici on pourrait publier un ordre au robot (changement de direction, etc.)
        self.status_var.set(f"Obstacle détecté → recalcul trajectoire ({label})")
        self.play_buzzer_pattern("obstacle")
        self.avoid_obstacle(label)

    def toggle_surveillance_mode(self):
        """Gère l'activation/désactivation du mode surveillance"""
        if self.surveillance_mode.get():
            # Vérifier que YOLO est activé
            if not self.yolo_enabled.get():
                self.show_toast("⚠️ Activez 'YOLO Person' d'abord pour la surveillance", duration=3000)
                self.surveillance_mode.set(False)
                return
            
            self.show_toast("🔍 Mode Surveillance ACTIVÉ", duration=3000)
            self.detection_count = 0  # Reset counter
            self.current_detections = 0  # Reset current detections
            self.surveillance_status_var.set("🔍 SURVEILLANCE ACTIVE")
            self.surveillance_status_label.config(text="Surveillance: ACTIVE", foreground="green")
            self.current_detection_summary = {"human": 0, "obstacle": 0}
            self.detection_count_label.config(text="Current: H=0 | O=0 | Total Alerts: 0")
            
            # Activer automatiquement YOLO si pas déjà fait
            if not self.yolo_enabled.get():
                self.yolo_enabled.set(True)
                self.show_toast("YOLO Person activé automatiquement")
        else:
            self.show_toast("🔍 Mode Surveillance DÉSACTIVÉ", duration=2000)
            self.surveillance_status_var.set("")
            self.surveillance_status_label.config(text="Surveillance: INACTIVE", foreground="red")

    def setup_gui(self):
        # Menu bar
        self.menubar = tk.Menu(self.root, bg="#f5f5f5", fg="#212121")
        self.root.config(menu=self.menubar)
        
        file_menu = tk.Menu(self.menubar, tearoff=0, bg="#f5f5f5", fg="#212121")
        file_menu.add_command(label="Load Image", command=self.load_image)
        file_menu.add_command(label="Save Image", command=self.save_image)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.on_closing)
        self.menubar.add_cascade(label="File", menu=file_menu)

        # Main layout
        self.main_frame = ttk.Frame(self.root, padding=10)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        # Status bar
        self.status_frame = ttk.Frame(self.main_frame, relief=tk.SUNKEN, borderwidth=1)
        self.status_frame.pack(side=tk.BOTTOM, fill=tk.X)
        self.status_var = tk.StringVar(value="Ready | Mode Réglage")
        ttk.Label(self.status_frame, textvariable=self.status_var).pack(side=tk.LEFT, padx=5)
        self.time_var = tk.StringVar()
        ttk.Label(self.status_frame, textvariable=self.time_var).pack(side=tk.RIGHT, padx=5)
        
        # Mode selector
        self.mode_selector = ttk.Combobox(self.status_frame, textvariable=self.mode, values=["Mode Réglage", "Run Mode"], state="readonly", width=15)
        self.mode_selector.pack(side=tk.RIGHT, padx=5)
        
        # Detection toggles
        ttk.Checkbutton(self.status_frame, text="YOLO Person", variable=self.yolo_enabled).pack(side=tk.RIGHT, padx=5)
        ttk.Checkbutton(self.status_frame, text="Face (Haar)", variable=self.face_enabled).pack(side=tk.RIGHT, padx=5)
        ttk.Checkbutton(self.status_frame, text="All Objects", variable=self.detect_all_objects).pack(side=tk.RIGHT, padx=5)
        ttk.Checkbutton(self.status_frame, text="Smart Obstacle", variable=self.smart_obstacle_mode).pack(side=tk.RIGHT, padx=5)
        ttk.Checkbutton(self.status_frame, text="🔔 Buzzer", variable=self.buzzer_enabled).pack(side=tk.RIGHT, padx=5)
        
        # Surveillance mode toggle
        surveillance_cb = ttk.Checkbutton(self.status_frame, text="🔍 Surveillance", variable=self.surveillance_mode, command=self.toggle_surveillance_mode)
        surveillance_cb.pack(side=tk.RIGHT, padx=5)
        
        # Surveillance status indicator
        self.surveillance_status_var = tk.StringVar(value="")
        ttk.Label(self.status_frame, textvariable=self.surveillance_status_var, foreground="#ff6b35", font=("Segoe UI", 9, "bold")).pack(side=tk.RIGHT, padx=5)
        
        self.update_time()

        # Paned window for resizable panels
        self.paned_window = ttk.PanedWindow(self.main_frame, orient=tk.HORIZONTAL)
        self.paned_window.pack(fill=tk.BOTH, expand=True)

        # Left panel: Video
        self.left_panel = ttk.Frame(self.paned_window)
        self.paned_window.add(self.left_panel, weight=1)

        self.canvas = tk.Canvas(self.left_panel, width=640, height=480, bg="#000000", highlightthickness=1, highlightbackground="#d4d4d4")
        self.canvas.pack(padx=5, pady=5)

        # Right panel: Controls
        self.right_panel = ttk.Frame(self.paned_window)
        self.paned_window.add(self.right_panel, weight=1)

        self.notebook = ttk.Notebook(self.right_panel)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # Surveillance Tab (simplified)
        self.inspection_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.inspection_frame, text="🔍 Surveillance")
        
        # Surveillance Controls
        ttk.Label(self.inspection_frame, text="Surveillance Settings", font=("Segoe UI", 12, "bold")).pack(pady=10)
        
        # YOLO Settings
        yolo_frame = ttk.LabelFrame(self.inspection_frame, text="YOLO Person Detection", padding=10)
        yolo_frame.pack(fill=tk.X, padx=10, pady=5)
        ttk.Label(yolo_frame, text="Confidence Threshold:").pack(side=tk.LEFT)
        ttk.Scale(yolo_frame, from_=0.1, to=1.0, orient=tk.HORIZONTAL, variable=self.params["yolo_confidence"], length=150).pack(side=tk.LEFT, padx=5)
        ttk.Label(yolo_frame, textvariable=self.params["yolo_confidence"]).pack(side=tk.LEFT, padx=5)
        
        # Face Detection Settings  
        face_frame = ttk.LabelFrame(self.inspection_frame, text="Face Detection (Haar)", padding=10)
        face_frame.pack(fill=tk.X, padx=10, pady=5)
        ttk.Label(face_frame, text="Scale Factor:").pack(side=tk.LEFT)
        ttk.Scale(face_frame, from_=1.05, to=1.5, orient=tk.HORIZONTAL, variable=self.params["face_scale_factor"], length=100).pack(side=tk.LEFT, padx=5)
        ttk.Label(face_frame, textvariable=self.params["face_scale_factor"]).pack(side=tk.LEFT, padx=5)
        ttk.Label(face_frame, text="Min Neighbors:").pack(side=tk.LEFT, padx=(20,0))
        ttk.Scale(face_frame, from_=3, to=10, orient=tk.HORIZONTAL, variable=self.params["face_min_neighbors"], length=100).pack(side=tk.LEFT, padx=5)
        # Affichage entier pour Min Neighbors
        min_neighbors_label = ttk.Label(face_frame, text="5")
        min_neighbors_label.pack(side=tk.LEFT, padx=5)
        
        def update_min_neighbors_label(*args):
            min_neighbors_label.config(text=str(int(self.params["face_min_neighbors"].get())))
        
        self.params["face_min_neighbors"].trace("w", update_min_neighbors_label)
        
        # Human Avoidance Settings
        human_avoid_frame = ttk.LabelFrame(self.inspection_frame, text="Human Avoidance", padding=10)
        human_avoid_frame.pack(fill=tk.X, padx=10, pady=5)
        ttk.Label(human_avoid_frame, text="Stop Duration (s):").pack(side=tk.LEFT)
        self.human_stop_duration_var = tk.DoubleVar(value=self.human_avoidance_stop_duration)
        ttk.Scale(human_avoid_frame, from_=1.0, to=10.0, orient=tk.HORIZONTAL, variable=self.human_stop_duration_var, length=150).pack(side=tk.LEFT, padx=5)
        ttk.Label(human_avoid_frame, textvariable=self.human_stop_duration_var).pack(side=tk.LEFT, padx=5)
        
        def update_stop_duration(*args):
            self.human_avoidance_stop_duration = self.human_stop_duration_var.get()
        
        self.human_stop_duration_var.trace("w", update_stop_duration)
        
        # Surveillance Status
        status_frame = ttk.LabelFrame(self.inspection_frame, text="Status", padding=10)
        status_frame.pack(fill=tk.X, padx=10, pady=5)
        self.surveillance_status_label = ttk.Label(status_frame, text="Surveillance: INACTIVE", foreground="red")
        self.surveillance_status_label.pack()
        self.detection_count_label = ttk.Label(status_frame, text="Current: H=0 | O=0 | Total Alerts: 0")
        self.detection_count_label.pack()

        # Settings Tab
        self.settings_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.settings_frame, text="⚙️ Settings")
        
        settings_inner = ttk.Frame(self.settings_frame)
        settings_inner.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # GPIO Settings
        gpio_frame = ttk.Frame(settings_inner)
        gpio_frame.pack(fill=tk.X, pady=5)
        ttk.Label(gpio_frame, text="GPIO Trigger Pin", width=20).pack(side=tk.LEFT, padx=5)
        self.gpio_label = ttk.Label(gpio_frame, text=f"Pin: {self.params['gpio_trigger_pin'].get() if self.params['gpio_trigger_pin'].get() != -1 else 'None'}")
        self.gpio_label.pack(side=tk.LEFT, padx=5)
        ttk.Button(gpio_frame, text="🔌 Setup GPIO", command=self.setup_gpio).pack(side=tk.LEFT, padx=5)
        
        # GPIO Simulation control buttons
        gpio_sim_frame = ttk.Frame(gpio_frame)
        gpio_sim_frame.pack(side=tk.LEFT, padx=5)
        ttk.Button(gpio_sim_frame, text="▶️ Start GPIO Sim", command=self.start_gpio_simulation).pack(side=tk.LEFT, padx=2)
        ttk.Button(gpio_sim_frame, text="⏹️ Stop GPIO Sim", command=self.stop_gpio_simulation).pack(side=tk.LEFT, padx=2)
        
        ttk.Button(settings_inner, text="💾 Save Settings", command=self.save_settings).pack(pady=5)

    def init_log(self):
        try:
            if not os.path.exists(self.log_file):
                with open(self.log_file, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["Timestamp", "ROI ID", "Inspection Type", "Result", "Details"])
        except Exception as e:
            self.show_toast(f"Log initialization failed: {e}")

    def update_time(self):
        self.time_var.set(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        self.root.after(1000, self.update_time)

    def show_toast(self, message, duration=2000):
        toast = tk.Toplevel(self.root)
        toast.overrideredirect(True)
        toast.configure(bg="#333333")
        tk.Label(toast, text=message, bg="#333333", fg="#ffffff", font=("Segoe UI", 10), padx=10, pady=5).pack()
        x = self.root.winfo_x() + self.root.winfo_width() - 200
        y = self.root.winfo_y() + 50
        toast.geometry(f"200x40+{x}+{y}")
        
        def fade_out():
            try:
                toast.destroy()
            except:
                pass
        
        toast.after(duration, fade_out)

    def update_mode(self, *args):
        if self.mode.get() == "Run Mode":
            self.show_toast("Mode simulation GPIO : aucune action réelle sur le hardware")
        else:
            self.show_toast("Mode Réglage activé")

    def setup_gpio(self):
        # Simplified GPIO setup
        self.show_toast("GPIO setup - Use Settings tab for configuration")

    def start_gpio_simulation(self):
        if self.gpio_thread and self.gpio_thread.is_alive():
            self.params["gpio_trigger_pin"].set(-1)
        
        # Auto-select GPIO pin 18 for simulation if none selected
        if self.params["gpio_trigger_pin"].get() == -1 and self.gpio_simulation:
            self.params["gpio_trigger_pin"].set(18)
            self.gpio_label.config(text="Pin: GPIO18 (Simulation)")
        
        if self.params["gpio_trigger_pin"].get() != -1:
            def simulate_gpio():
                trigger_count = 0
                while self.params["gpio_trigger_pin"].get() != -1:
                    if self.mode.get() == "Run Mode":
                        # --- Simulation seulement si self.gpio_simulation ---
                        if self.gpio_simulation:
                            # Increased trigger probability for testing
                            self.gpio_trigger_active = np.random.choice([True, False], p=[0.3, 0.7])
                            if self.gpio_trigger_active:
                                trigger_count += 1
                                self.root.after(0, lambda: self.show_toast(f"GPIO Trigger #{trigger_count}"))
                                # self.root.after(0, self.run_cycle_logic)
                        else:
                            # Ici tu peux mettre le vrai code GPIO sur Raspberry Pi
                            pass
                    time.sleep(1.0)  # Increased interval for better visibility
            self.gpio_thread = threading.Thread(target=simulate_gpio, daemon=True)
            self.gpio_thread.start()
            self.show_toast("GPIO simulation started")

    def stop_gpio_simulation(self):
        """Stop GPIO simulation"""
        if self.gpio_thread and self.gpio_thread.is_alive():
            self.params["gpio_trigger_pin"].set(-1)
            self.gpio_label.config(text="Pin: None")
            self.show_toast("GPIO simulation stopped")
        else:
            self.show_toast("GPIO simulation not running")

    def check_gpio_status(self):
        """Debug GPIO simulation status"""
        status_msg = f"""GPIO Status:
Mode: {self.mode.get()}
GPIO Available: {GPIO_AVAILABLE}
GPIO Simulation: {self.gpio_simulation}
GPIO Pin: {self.params['gpio_trigger_pin'].get()}
GPIO Thread: {'Running' if self.gpio_thread and self.gpio_thread.is_alive() else 'Stopped'}
ROIs: {len(self.rois)}
Cycle Features: {sum(1 for v in self.surveillance_features.values() if v.get())} enabled"""
        
        popup = tk.Toplevel(self.root)
        popup.title("GPIO Status")
        popup.geometry("400x200")
        tk.Label(popup, text=status_msg, font=("Courier", 10), justify=tk.LEFT).pack(padx=10, pady=10)
        ttk.Button(popup, text="Close", command=popup.destroy).pack(pady=5)

    def update_video(self):
        try:
            if self.use_static_image:
                frame = self.static_image.copy()
            else:
                ret, frame = self.cap.read()
                if not ret:
                    self.show_toast("Failed to capture frame")
                    return

            # --- YOLO person detection when enabled ---
            if self.yolo_enabled.get():
                self.ensure_yolo_loaded()
                try:
                    classes_filter = None if self.detect_all_objects.get() else [0]
                    results = self.yolo_model.predict(
                        frame,
                        classes=classes_filter,
                        conf=self.params["yolo_confidence"].get(),
                        verbose=False,
                        save=False,
                        save_txt=False,
                        save_conf=False,
                    )
                    self.current_detections = 0  # Reset compteur frame
                    self.current_detection_summary = {"human": 0, "obstacle": 0}

                    for r in results:
                        if getattr(r, 'boxes', None) is None:
                            continue
                        for b in r.boxes:
                            x1, y1, x2, y2 = map(int, b.xyxy[0])
                            conf = float(b.conf[0]) if getattr(b, 'conf', None) is not None else 0.0
                            cls_id = int(b.cls[0]) if getattr(b, 'cls', None) is not None else None
                            label = "unknown"
                            if self.yolo_model and hasattr(self.yolo_model, "names") and cls_id is not None:
                                label = self.yolo_model.names.get(cls_id, str(cls_id))
                            elif cls_id is not None:
                                label = str(cls_id)

                            is_human = cls_id in self.human_class_ids if cls_id is not None else False
                            category = "human" if is_human else "obstacle"
                            color = (0, 255, 0) if is_human else (0, 165, 255)
                            self.current_detection_summary[category] += 1

                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                            cv2.putText(
                                frame,
                                f"{label} {conf:.2f}",
                                (x1, y1 - 6),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                color,
                                1,
                            )

                            self.current_detections += 1  # Compter chaque détection

                            # Surveillance mode - alerte si confiance élevée
                            if is_human and self.surveillance_mode.get() and conf >= self.alert_threshold.get():
                                self.handle_surveillance_alert(conf)
                            elif not is_human:
                                self.handle_obstacle_detection(label, conf)
                    
                    # Mettre à jour le compteur de détections en temps réel (optimisé)
                    if hasattr(self, 'detection_count_label'):
                        human_count = self.current_detection_summary.get("human", 0)
                        obstacle_count = self.current_detection_summary.get("obstacle", 0)
                        summary_text = f"Current: H={human_count} | O={obstacle_count} | Total Alerts: {self.detection_count}"
                        if summary_text != getattr(self, '_last_displayed_summary', ""):
                            self.detection_count_label.config(text=summary_text)
                            self._last_displayed_summary = summary_text
                        
                except Exception as yerr:
                    self.show_toast(f"YOLO error: {yerr}")
                    self.yolo_enabled.set(False)

            # --- Face detection (Haar) when enabled ---
            if self.face_enabled.get():
                self.ensure_haar_loaded()
                try:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = self.face_cascade.detectMultiScale(gray, 
                                                               scaleFactor=self.params["face_scale_factor"].get(), 
                                                               minNeighbors=self.params["face_min_neighbors"].get(), 
                                                               minSize=(60, 60))
                    for (x, y, w, h) in faces:
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                        cv2.putText(frame, "face", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                except Exception as herr:
                    self.show_toast(f"Face error: {herr}")
                    self.face_enabled.set(False)

            # Affichage image
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            img = img.resize((640, 480), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(image=img)
            self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)

            self.root.after(40, self.update_video)  # 40 ms = ~25 fps (plus fluide)
        except Exception as e:
            self.show_toast(f"Video update error: {e}")

    def load_image(self):
        filename = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if filename:
            self.static_image = cv2.imread(filename)
            self.use_static_image = True
            self.show_toast(f"Image loaded: {os.path.basename(filename)}")

    def save_image(self):
        if hasattr(self, 'photo'):
            filename = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG files", "*.png")])
            if filename:
                # Save current frame
                self.show_toast("Image saved")

    def save_settings(self):
        settings = {
            "params": {k: v.get() for k, v in self.params.items()},
            "surveillance_features": {k: v.get() for k, v in self.surveillance_features.items()},
            "behavior_flags": {k: v.get() for k, v in self.behavior_flags.items()},
            "human_avoidance": {
                "stop_duration": self.human_avoidance_stop_duration,
                "turn_duration": self.human_avoidance_turn_duration,
            }
        }
        try:
            with open("settings.json", "w") as f:
                json.dump(settings, f, indent=2)
            self.show_toast("Settings saved")
        except Exception as e:
            self.show_toast(f"Error saving settings: {e}")

    def load_settings(self):
        try:
            if os.path.exists("settings.json"):
                with open("settings.json", "r") as f:
                    config = json.load(f)
                    for k, v in config.get("params", {}).items():
                        if k in self.params:
                            self.params[k].set(v)
                    for k, v in config.get("surveillance_features", {}).items():
                        if k in self.surveillance_features:
                            self.surveillance_features[k].set(v)
                    for k, v in config.get("behavior_flags", {}).items():
                        if k in self.behavior_flags:
                            self.behavior_flags[k].set(v)
                    # Charger les paramètres d'évitement d'humain
                    human_avoid = config.get("human_avoidance", {})
                    if "stop_duration" in human_avoid:
                        self.human_avoidance_stop_duration = human_avoid["stop_duration"]
                        # Mettre à jour la variable UI si elle existe déjà (après setup_gui)
                        if hasattr(self, 'human_stop_duration_var'):
                            self.human_stop_duration_var.set(self.human_avoidance_stop_duration)
                    if "turn_duration" in human_avoid:
                        self.human_avoidance_turn_duration = human_avoid["turn_duration"]
        except Exception as e:
            print(f"Error loading settings: {e}")

    def on_closing(self):
        if self.cap:
            self.cap.release()
        if GPIO_AVAILABLE:
            try:
                GPIO.cleanup()
            except:
                pass
        if self.motor_bridge:
            self.motor_bridge.close()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = VisionHMI(root)
    root.mainloop()
