# Bakery Object Detection & Automated Pricing

This repository contains a Flask-based web application designed for the bakery industry. Using the **YOLO (You Only Look Once)** model, the application identifies bakery items (like Croissants, Muffins, and Bread Sticks) and automatically calculates the total price based on detected items.

<div align="center">
    <img src="./img1.jpg" width="80%" height="auto" alt="Bakery Detection Result">
    <p><i>Example: Automated detection and pricing for bakery items.</i></p>
</div>

---

## 🌟 Features

- **Automated Pricing:** Detects bakery items and calculates the total price in THB.
- **Image Upload:** Upload photos of bakery trays to get an instant receipt breakdown.
- **Real-time Detection:** Process video streams for fast-paced checkout counters.
- **YOLO Powered:** High-speed and accurate detection using the Ultralytics framework.

## 🛠️ Requirements

- **Python 3.8+**
- **Flask:** For the web interface.
- **Ultralytics (YOLO):** For the object detection engine.
- **OpenCV-Python:** For image processing.
- **Pillow & Numpy:** For data handling.

## 🚀 Setup & Installation

1. **Clone the repository:**
```bash
git clone [https://github.com/Archie-1308/Object-DetectionAIE455.git](https://github.com/Archie-1308/Object-DetectionAIE455.git)
cd Object-DetectionAIE455