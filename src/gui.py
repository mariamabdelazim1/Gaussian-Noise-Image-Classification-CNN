from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

from PIL import Image, ImageTk

from predict import predict_image


class ClassifierGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Noisy Image Classifier")
        self.geometry("620x560")
        self.configure(padx=18, pady=18)
        self.preview_label = tk.Label(self, text="Choose an external image")
        self.preview_label.pack(pady=10)
        self.processed_label = tk.Label(self, text="")
        self.processed_label.pack(pady=10)
        self.result_var = tk.StringVar(value="No prediction yet")
        tk.Button(self, text="Browse and classify", command=self.choose_image).pack(pady=8)
        tk.Label(self, textvariable=self.result_var, font=("Arial", 14), wraplength=560, justify="left").pack(pady=12)
        self.photo = None
        self.processed_photo = None

    def choose_image(self) -> None:
        file_name = filedialog.askopenfilename(
            title="Select image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("All files", "*.*")],
        )
        if not file_name:
            return
        path = Path(file_name)
        try:
            image = Image.open(path).convert("RGB")
            image.thumbnail((420, 320))
            self.photo = ImageTk.PhotoImage(image)
            self.preview_label.configure(image=self.photo, text="")
            label, confidence, scores, processed_output = predict_image(path)
            processed = Image.open(processed_output).convert("RGB")
            processed.thumbnail((420, 220))
            self.processed_photo = ImageTk.PhotoImage(processed)
            self.processed_label.configure(image=self.processed_photo, text="")
            score_text = ", ".join(f"{name}: {score:.1%}" for name, score in scores.items())
            self.result_var.set(
                f"Prediction: {label}\n"
                f"Confidence: {confidence:.1%}\n"
                f"Raw model scores: {score_text}\n"
                f"Processed image saved to: {processed_output}"
            )
        except Exception as exc:
            messagebox.showerror("Prediction failed", str(exc))


if __name__ == "__main__":
    ClassifierGUI().mainloop()
