from flask import Flask, request, render_template, send_file, Response
from werkzeug.utils import secure_filename
import io
from ultralytics import YOLO
import numpy as np
from PIL import Image
import cv2
import os

app = Flask(__name__)
# สร้างโฟลเดอร์ uploads ถ้ายังไม่มี
if not os.path.exists('uploads/'):
    os.makedirs('uploads/')
app.config['UPLOAD_FOLDER'] = 'uploads/'

class Detection:
    def __init__(self):
        self.model = YOLO(r"object_detection/best.pt")
        print("Model Classes:", self.model.names) 
        
        self.prices = {
            "chocolate mini muffin": 21,
            "chocostick": 22,
            "croissant": 48,
            "shiopan bread": 45
        }

    def predict_and_detect(self, img, conf=0.25):
        results = self.model.predict(img, conf=conf)
        total_price = 0
        
        for result in results:
            for box in result.boxes:
                # 1. ดึงพิกัดและข้อมูลวัตถุ
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                class_id = int(box.cls[0])
                item_name = self.model.names[class_id]
                
                # 2. ดึงราคา
                price = self.prices.get(item_name, 0)
                total_price += price
                
                # 3. เตรียมข้อความแสดงผล (ชื่อสินค้า + ราคา)
                display_text = f"{item_name}: {price} THB"

                # 4. วาดภาพประกอบ
                # วาดเส้นกรอบเป็นสีเขียวเหมือนเดิม (0, 255, 0) แต่เพิ่มความหนาเป็น 4
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 4) 
                
                # เปลี่ยนสีตัวหนังสือเป็นสีดำ (0, 0, 0) และปรับขนาดให้ใหญ่ขึ้น
                cv2.putText(img, display_text, (x1, y1 - 15), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)

        # 5. วาด "ราคารวม" ไว้ที่มุมซ้ายบน
        # เปลี่ยนจากสีแดงเป็นสีดำ (0, 0, 0) และปรับขนาดให้ใหญ่พิเศษ
        cv2.putText(img, f"TOTAL: {total_price} THB", (30, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 5)
                    
        return img

    def detect_from_image(self, image):
        return self.predict_and_detect(image, conf=0.25)

detection = Detection()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/object-detection/', methods=['POST'])
def apply_detection():
    if 'image' not in request.files:
        return 'No file part'
    file = request.files['image']
    if file.filename == '':
        return 'No selected file'

    if file:
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        
        img = cv2.imread(file_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # รัน AI ตรวจจับ
        img = detection.detect_from_image(img)
        
        output = Image.fromarray(img)
        buf = io.BytesIO()
        output.save(buf, format="PNG")
        buf.seek(0)

        os.remove(file_path)
        return send_file(buf, mimetype='image/png')

@app.route('/video')
def index_video():
    return render_template('video.html')

def gen_frames():
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        
        frame = detection.detect_from_image(frame)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=8000, debug=True)


