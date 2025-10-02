import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import os
import numpy as np
import cv2
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

def gobar_feature_extractor(pil_img, num_cells=4, bins=8):
    img = np.array(pil_img.convert("L"))
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    angle = cv2.phase(gx, gy, angleInDegrees=True)

    h, w = img.shape
    cell_h, cell_w = h // num_cells, w // num_cells
    features = []

    for i in range(num_cells):
        for j in range(num_cells):
            cell_mag = magnitude[i * cell_h:(i + 1) * cell_h, j * cell_w:(j + 1) * cell_w]
            cell_angle = angle[i * cell_h:(i + 1) * cell_h, j * cell_w:(j + 1) * cell_w]
            hist, _ = np.histogram(cell_angle, bins=bins, range=(0, 360), weights=cell_mag)
            features.extend(hist)
    return np.array(features)

def load_images(dataset_path):
    images = []
    image_files = []
    for root, _, files in os.walk(dataset_path):
        for filename in files:
            if filename.lower().endswith((".png", ".jpg", ".jpeg")):
                img_path = os.path.join(root, filename)
                try:
                    img = Image.open(img_path).resize((224, 224))
                    images.append(img)
                    image_files.append(img_path)
                except:
                    continue
    return images, image_files

def extract_features(images):
    feature_vectors = [gobar_feature_extractor(img) for img in images]
    return normalize(np.array(feature_vectors))

class ImageRetrievalApp:
    def __init__(self, master):
        self.master = master
        self.master.title("CBIR - GOBAR Based")
        self.master.geometry("1200x800")
        self.master.configure(bg="#d0e9f5")

        self.dataset_path = None
        self.dataset_features = None
        self.image_files = []

        self.create_header()
        self.create_buttons()
        self.create_dropdown_menu()
        self.create_query_image_section()
        self.create_similar_images_frame()
        self.create_status_bar()

    def create_header(self):
        header_frame = tk.Frame(self.master, bg="#003366")
        header_frame.pack(fill=tk.X, padx=10, pady=10)

        header_text_frame = tk.Frame(header_frame, bg="#003366")
        header_text_frame.pack(side=tk.LEFT, padx=10)

        tk.Label(header_text_frame, text="CBIR System (GOBAR Feature Extraction)", font=("Helvetica", 22, "bold"), bg="#003366", fg="#ffffff").pack(anchor=tk.W)
        tk.Label(header_text_frame, text="Search similar images using gradient-based orientation histograms", font=("Helvetica", 12), bg="#003366", fg="#cccccc").pack(anchor=tk.W)
        tk.Label(header_text_frame, text="Developer: Lopamudra Khuntia", font=("Helvetica", 10, "italic"), bg="#003366", fg="#aaaaaa").pack(anchor=tk.W)

        try:
            logo = Image.open("logo.jpeg").resize((80, 80)).convert("RGBA")
            mask = Image.new("L", (80, 80), 0)
            for x in range(80):
                for y in range(80):
                    dx = x - 40
                    dy = y - 40
                    if dx*dx + dy*dy <= 40*40:
                        mask.putpixel((x, y), 255)

            circular_logo = Image.new("RGBA", (80, 80), (0, 0, 0, 0))
            circular_logo.paste(logo, (0, 0), mask=mask)
            self.logo_img = ImageTk.PhotoImage(circular_logo)
            logo_label = tk.Label(header_frame, image=self.logo_img, bg="#003366")
            logo_label.pack(side=tk.RIGHT, padx=10)
        except Exception as e:
            print("Logo load error:", e)
            pass

    def create_buttons(self):
        btn_frame = tk.Frame(self.master, bg="#d0e9f5")
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="Select Dataset Folder", command=self.select_dataset, bg="#007acc", fg="white", width=22, font=("Helvetica", 10)).pack(side=tk.LEFT, padx=10)
        tk.Button(btn_frame, text="Select Query Image", command=self.load_query_image, bg="#28a745", fg="white", width=22, font=("Helvetica", 10)).pack(side=tk.LEFT, padx=10)
        tk.Button(btn_frame, text="Clear Canvas", command=self.clear_canvas, bg="#dc3545", fg="white", width=18, font=("Helvetica", 10)).pack(side=tk.LEFT, padx=10)
        tk.Button(btn_frame, text="About App", command=self.show_about_info, bg="#6f42c1", fg="white", width=15, font=("Helvetica", 10)).pack(side=tk.LEFT, padx=10)

    def create_dropdown_menu(self):
        dropdown_frame = tk.Frame(self.master, bg="#d0e9f5")
        dropdown_frame.pack(pady=5)

        tk.Label(dropdown_frame, text="Browse Dataset Images:", font=("Helvetica", 10, "bold"), bg="#d0e9f5").pack(side=tk.LEFT, padx=10)

        self.dropdown_var = tk.StringVar()
        self.dropdown = ttk.Combobox(dropdown_frame, textvariable=self.dropdown_var, state="readonly", width=50)
        self.dropdown.pack(side=tk.LEFT)
        self.dropdown.bind("<<ComboboxSelected>>", self.show_selected_image)

    def create_query_image_section(self):
        self.query_frame = tk.Frame(self.master, bg="#ffffff", bd=2, relief="ridge")
        self.query_frame.pack(pady=10)

        tk.Label(self.query_frame, text="Query Image:", font=("Helvetica", 11, "bold"), bg="#ffffff").pack(anchor=tk.W, padx=10, pady=5)

        self.canvas = tk.Canvas(self.query_frame, width=180, height=180, bg="white", bd=1, relief="sunken")
        self.canvas.pack(pady=5)

    def create_similar_images_frame(self):
        self.similar_frame = tk.Frame(self.master, bg="#f9f9f9")
        self.similar_frame.pack(pady=10, fill=tk.BOTH, expand=True)

        tk.Label(self.similar_frame, text="Top Similar Images:", font=("Helvetica", 12, "bold"), bg="#f9f9f9").pack(anchor=tk.W, padx=10)

        canvas_container = tk.Frame(self.similar_frame, bg="#f9f9f9")
        canvas_container.pack(fill=tk.BOTH, expand=True)

        self.similar_canvas = tk.Canvas(canvas_container, height=180, bg="#f9f9f9", highlightthickness=0)
        self.scrollbar = tk.Scrollbar(canvas_container, orient=tk.HORIZONTAL, command=self.similar_canvas.xview)
        self.similar_canvas.configure(xscrollcommand=self.scrollbar.set)

        self.similar_container = tk.Frame(self.similar_canvas, bg="#f9f9f9")
        self.similar_canvas.create_window((0, 0), window=self.similar_container, anchor="nw")

        self.similar_container.bind("<Configure>", lambda e: self.similar_canvas.configure(scrollregion=self.similar_canvas.bbox("all")))

        self.similar_canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.scrollbar.pack(side=tk.BOTTOM, fill=tk.X)

    def create_status_bar(self):
        self.status = tk.Label(self.master, text="Welcome to CBIR System!", bd=1, relief=tk.SUNKEN, anchor=tk.W, bg="#f0f0f0", font=("Helvetica", 10))
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    def select_dataset(self):
        self.dataset_path = filedialog.askdirectory()
        if self.dataset_path:
            self.status.config(text="Loading dataset...")
            self.master.update()
            self.load_dataset_features()

    def load_query_image(self):
        query_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
        if query_path:
            try:
                query_img = Image.open(query_path).resize((224, 224)).convert("RGB")
                img_display = query_img.resize((140, 140))
                img_tk = ImageTk.PhotoImage(img_display)
                self.canvas.delete("all")
                self.canvas.create_image(90, 90, anchor=tk.CENTER, image=img_tk)
                self.canvas.create_text(90, 170, text=os.path.basename(query_path), font=("Helvetica", 9))
                self.canvas.query_img_ref = img_tk
                self.show_similar_images(query_img)
            except:
                messagebox.showerror("Error", "Failed to load image.")

    def show_selected_image(self, event):
        selected_path = self.dropdown_var.get()
        if selected_path:
            try:
                img = Image.open(selected_path).resize((224, 224)).convert("RGB")
                img_display = img.resize((140, 140))
                img_tk = ImageTk.PhotoImage(img_display)
                self.canvas.delete("all")
                self.canvas.create_image(90, 90, anchor=tk.CENTER, image=img_tk)
                self.canvas.create_text(90, 170, text=os.path.basename(selected_path), font=("Helvetica", 9))
                self.canvas.selected_img_ref = img_tk
                self.show_similar_images(img)
            except:
                pass

    def load_dataset_features(self):
        try:
            images, image_files = load_images(self.dataset_path)
            self.image_files = image_files
            self.dataset_features = extract_features(images)
            self.dropdown["values"] = image_files
            self.status.config(text="Dataset loaded. Now select a query image.")
        except Exception as e:
            self.status.config(text="Error loading dataset.")
            messagebox.showerror("Error", str(e))

    def clear_canvas(self):
        self.canvas.delete("all")
        for widget in self.similar_container.winfo_children():
            widget.destroy()
        self.status.config(text="Canvas cleared.")

    def show_about_info(self):
        about_window = tk.Toplevel(self.master)
        about_window.title("About Application")
        about_window.geometry("650x550")

        frame = tk.Frame(about_window, bg="#eef6fb")
        frame.pack(fill=tk.BOTH, expand=True)

        text = tk.Text(frame, wrap=tk.WORD, font=("Helvetica", 12), bg="#eef6fb", fg="#000000")
        text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scrollbar = tk.Scrollbar(frame, command=text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        text.config(yscrollcommand=scrollbar.set)

        content = (
            "CBIR (Content-Based Image Retrieval) System\n\n"
            "\ud83d\udccc Objective:\n"
            "To retrieve visually similar images from a dataset based on image content rather than metadata.\n\n"
            "\ud83d\udd11 Main Key Features:\n"
            "- GOBAR Feature Extraction using gradient orientation histograms\n"
            "- Cosine similarity-based retrieval\n"
            "- Dropdown image navigation\n"
            "- Smooth UI using Tkinter\n"
            "- Face and object detection extensions planned\n\n"
            "\ud83c\udf0d Social Impact:\n"
            "This system can assist in medical imaging, e-commerce, digital libraries, forensic analysis, etc.\n\n"
            "Developed By: Lopamudra Khuntia\n"
            "Institute: Berhampur University\n"
            "Version: 2.0"
        )
        text.insert(tk.END, content)
        text.config(state=tk.DISABLED)

    def show_similar_images(self, query_img):
        if self.dataset_features is None:
            messagebox.showwarning("Warning", "Please load the dataset first.")
            return

        query_feature = gobar_feature_extractor(query_img)
        query_feature = normalize(query_feature.reshape(1, -1))
        similarities = cosine_similarity(query_feature, self.dataset_features)[0]
        top_indices = np.argsort(similarities)[::-1][:10]

        for widget in self.similar_container.winfo_children():
            widget.destroy()

        for idx in top_indices:
            img_path = self.image_files[idx]
            sim_score = similarities[idx]
            try:
                sim_img = Image.open(img_path).resize((100, 100))
                img_tk = ImageTk.PhotoImage(sim_img)
                frame = tk.Frame(self.similar_container, bg="#f9f9f9", bd=1, relief=tk.SOLID)
                frame.pack(side=tk.LEFT, padx=5)

                lbl = tk.Label(frame, image=img_tk, bg="#f9f9f9")
                lbl.image = img_tk
                lbl.pack()

                def zoom_img(event, img_path=img_path):
                    zoom_img = Image.open(img_path)
                    zoom_img.show()

                def on_hover_enter(e, w=lbl):
                    w.config(bg="#e0f7fa")
                    w.scale = 1.1
                    w.config(width=110, height=110)

                def on_hover_leave(e, w=lbl):
                    w.config(bg="#f9f9f9")
                    w.scale = 1
                    w.config(width=100, height=100)

                lbl.bind("<Enter>", on_hover_enter)
                lbl.bind("<Leave>", on_hover_leave)
                lbl.bind("<Button-1>", zoom_img)

                tk.Label(frame, text=os.path.basename(img_path), font=("Helvetica", 8), bg="#f9f9f9").pack()
                tk.Label(frame, text=f"Score: {sim_score:.2f}", font=("Helvetica", 8), bg="#f9f9f9").pack()
            except:
                continue

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageRetrievalApp(root)
    root.mainloop()
