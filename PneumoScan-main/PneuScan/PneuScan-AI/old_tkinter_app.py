import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from ultralytics import YOLO
import os


# ============================================================
# LOAD TRAINED YOLO MODEL
# ============================================================

MODEL_PATH = "best.pt"

model = YOLO(MODEL_PATH)


# ============================================================
# APPLICATION
# ============================================================

class PneumoniaApp:

    def __init__(self, root):

        self.root = root
        self.root.title("Pneumonia X-Ray Screening")
        self.root.geometry("1200x750")
        self.root.minsize(1000, 650)
        self.root.configure(bg="#eef4f8")

        self.image_path = None
        self.photo = None

        # ----------------------------------------------------
        # HEADER
        # ----------------------------------------------------

        header = tk.Frame(
            root,
            bg="#123b5d",
            height=90
        )
        header.pack(fill="x")
        header.pack_propagate(False)

        title = tk.Label(
            header,
            text="🩻  PNEUMONIA X-RAY SCREENING",
            font=("Arial", 24, "bold"),
            fg="white",
            bg="#123b5d"
        )
        title.pack(pady=(15, 0))

        subtitle = tk.Label(
            header,
            text="AI-assisted chest X-ray screening",
            font=("Arial", 11),
            fg="#d8eaf5",
            bg="#123b5d"
        )
        subtitle.pack()

        # ----------------------------------------------------
        # MAIN AREA
        # ----------------------------------------------------

        main = tk.Frame(
            root,
            bg="#eef4f8"
        )
        main.pack(
            fill="both",
            expand=True,
            padx=25,
            pady=20
        )

        # ----------------------------------------------------
        # LEFT PANEL
        # ----------------------------------------------------

        left_panel = tk.Frame(
            main,
            bg="white",
            bd=1,
            relief="solid"
        )

        left_panel.pack(
            side="left",
            fill="both",
            expand=True,
            padx=(0, 12)
        )

        image_title = tk.Label(
            left_panel,
            text="Chest X-Ray",
            font=("Arial", 17, "bold"),
            bg="white",
            fg="#123b5d"
        )

        image_title.pack(pady=(15, 8))

        # Image display area

        self.image_area = tk.Frame(
            left_panel,
            bg="#17232e"
        )

        self.image_area.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=10
        )

        self.image_label = tk.Label(
            self.image_area,
            text="Upload an X-ray image",
            font=("Arial", 15),
            fg="#b9c8d3",
            bg="#17232e"
        )

        self.image_label.pack(
            fill="both",
            expand=True
        )

        # ----------------------------------------------------
        # RIGHT PANEL
        # ----------------------------------------------------

        right_panel = tk.Frame(
            main,
            bg="white",
            width=330,
            bd=1,
            relief="solid"
        )

        right_panel.pack(
            side="right",
            fill="y"
        )

        right_panel.pack_propagate(False)

        # Right panel title

        result_title = tk.Label(
            right_panel,
            text="X-Ray Analysis",
            font=("Arial", 18, "bold"),
            bg="white",
            fg="#123b5d"
        )

        result_title.pack(
            pady=(25, 20)
        )

        # ----------------------------------------------------
        # UPLOAD BUTTON
        # ----------------------------------------------------

        upload_button = tk.Button(
            right_panel,
            text="📂  UPLOAD X-RAY",
            command=self.upload_image,
            font=("Arial", 13, "bold"),
            bg="#1976d2",
            fg="white",
            activebackground="#125ca3",
            activeforeground="white",
            relief="flat",
            cursor="hand2",
            height=2
        )

        upload_button.pack(
            fill="x",
            padx=30,
            pady=8
        )

        # ----------------------------------------------------
        # ANALYZE BUTTON
        # ----------------------------------------------------

        analyze_button = tk.Button(
            right_panel,
            text="🔍  ANALYZE X-RAY",
            command=self.analyze_image,
            font=("Arial", 13, "bold"),
            bg="#16834f",
            fg="white",
            activebackground="#10643c",
            activeforeground="white",
            relief="flat",
            cursor="hand2",
            height=2
        )

        analyze_button.pack(
            fill="x",
            padx=30,
            pady=8
        )

        # ----------------------------------------------------
        # NEW SCAN BUTTON
        # ----------------------------------------------------

        new_button = tk.Button(
            right_panel,
            text="🔄  NEW SCAN",
            command=self.new_scan,
            font=("Arial", 13, "bold"),
            bg="#607d8b",
            fg="white",
            activebackground="#455a64",
            activeforeground="white",
            relief="flat",
            cursor="hand2",
            height=2
        )

        new_button.pack(
            fill="x",
            padx=30,
            pady=8
        )

        # ----------------------------------------------------
        # RESULT BOX
        # ----------------------------------------------------

        result_frame = tk.Frame(
            right_panel,
            bg="#f1f6f9",
            bd=1,
            relief="solid"
        )

        result_frame.pack(
            fill="x",
            padx=25,
            pady=(30, 10)
        )

        result_heading = tk.Label(
            result_frame,
            text="RESULT",
            font=("Arial", 12, "bold"),
            bg="#f1f6f9",
            fg="#123b5d"
        )

        result_heading.pack(
            pady=(15, 8)
        )

        self.result_label = tk.Label(
            result_frame,
            text="Waiting for X-ray",
            font=("Arial", 13, "bold"),
            bg="#f1f6f9",
            fg="#607d8b",
            wraplength=270,
            justify="center"
        )

        self.result_label.pack(
            padx=15,
            pady=(5, 20)
        )

        # ----------------------------------------------------
        # INFORMATION
        # ----------------------------------------------------

        info = tk.Label(
            right_panel,
            text=(
                "Supported formats:\n"
                "JPG • JPEG • PNG\n\n"
                "Upload a chest X-ray and\n"
                "click ANALYZE X-RAY."
            ),
            font=("Arial", 10),
            bg="white",
            fg="#607d8b",
            justify="center"
        )

        info.pack(
            pady=20
        )

        # ----------------------------------------------------
        # FOOTER
        # ----------------------------------------------------

        footer = tk.Label(
            root,
            text="AI-assisted screening tool • For research and educational use",
            font=("Arial", 9),
            bg="#eef4f8",
            fg="#607d8b"
        )

        footer.pack(
            pady=(0, 10)
        )

        # ----------------------------------------------------
        # WINDOW RESIZE EVENT
        # ----------------------------------------------------

        self.root.bind(
            "<Configure>",
            self.on_resize
        )

    # ========================================================
    # UPLOAD IMAGE
    # ========================================================

    def upload_image(self):

        path = filedialog.askopenfilename(
            title="Select Chest X-Ray",
            filetypes=[
                ("JPEG images", "*.jpg *.jpeg"),
                ("PNG images", "*.png"),
                ("All image files", "*.jpg *.jpeg *.png")
            ]
        )

        if not path:
            return

        self.image_path = path

        try:

            image = Image.open(path)

            image.load()

            self.display_image(image)

            self.result_label.config(
                text="X-ray uploaded.\nClick ANALYZE X-RAY.",
                fg="#1976d2"
            )

            print("Selected image:")
            print(path)

            print("Original image size:")
            print(image.size)

        except Exception as e:

            messagebox.showerror(
                "Upload Error",
                str(e)
            )

    # ========================================================
    # DISPLAY IMAGE
    # ========================================================

    def display_image(self, image):

        image = image.copy()

        if image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGB")

        # Get available display area

        self.root.update_idletasks()

        available_width = self.image_area.winfo_width()
        available_height = self.image_area.winfo_height()

        # Safe minimum values

        if available_width < 100:
            available_width = 750

        if available_height < 100:
            available_height = 500

        # Leave some padding

        max_width = available_width - 30
        max_height = available_height - 30

        # Resize while keeping original aspect ratio

        image.thumbnail(
            (max_width, max_height),
            Image.Resampling.LANCZOS
        )

        self.photo = ImageTk.PhotoImage(image)

        self.image_label.config(
            image=self.photo,
            text=""
        )

    # ========================================================
    # ANALYZE IMAGE
    # ========================================================

    def analyze_image(self):

        if not self.image_path:

            messagebox.showwarning(
                "No Image",
                "Please upload an X-ray first."
            )

            return

        try:

            self.result_label.config(
                text="Analyzing X-ray...",
                fg="#1976d2"
            )

            self.root.update()

            # ------------------------------------------------
            # YOLO PREDICTION
            # ------------------------------------------------

            results = model.predict(
                source=self.image_path,
                conf=0.10,
                imgsz=640,
                verbose=False
            )

            result = results[0]

            boxes = len(result.boxes)

            print(
                "Detected boxes:",
                boxes
            )

            # ------------------------------------------------
            # NO DETECTION
            # ------------------------------------------------

            if boxes == 0:

                self.result_label.config(
                    text=(
                        "🟢\n\n"
                        "No pneumonia region detected"
                    ),
                    fg="#16834f"
                )

                original = Image.open(
                    self.image_path
                )

                self.display_image(original)

                return

            # ------------------------------------------------
            # DRAW DETECTION BOXES
            # ------------------------------------------------

            annotated = result.plot()

            # YOLO gives BGR
            # Convert BGR → RGB

            annotated_rgb = annotated[:, :, ::-1]

            annotated_image = Image.fromarray(
                annotated_rgb
            )

            # Display annotated image

            self.display_image(
                annotated_image
            )

            # ------------------------------------------------
            # SAVE RESULT
            # ------------------------------------------------

            os.makedirs(
                "runs/app_predictions",
                exist_ok=True
            )

            filename = os.path.basename(
                self.image_path
            )

            output_path = os.path.join(
                "runs/app_predictions",
                "prediction_" + filename
            )

            annotated_image.save(
                output_path
            )

            print(
                "Prediction saved:",
                output_path
            )

            # ------------------------------------------------
            # RESULT
            # ------------------------------------------------

            self.result_label.config(
                text=(
                    "🔴\n\n"
                    "Pneumonia region detected\n\n"
                    f"Detected regions: {boxes}"
                ),
                fg="#d32f2f"
            )

        except Exception as e:

            messagebox.showerror(
                "Prediction Error",
                str(e)
            )

            print(
                "ERROR:",
                e
            )

    # ========================================================
    # NEW SCAN
    # ========================================================

    def new_scan(self):

        self.image_path = None

        self.photo = None

        self.image_label.config(
            image="",
            text="Upload an X-ray image"
        )

        self.result_label.config(
            text="Waiting for X-ray",
            fg="#607d8b"
        )

    # ========================================================
    # RESIZE EVENT
    # ========================================================

    def on_resize(self, event):

        if self.image_path:

            try:

                image = Image.open(
                    self.image_path
                )

                self.display_image(
                    image
                )

            except Exception:
                pass


# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = PneumoniaApp(root)

    root.mainloop()