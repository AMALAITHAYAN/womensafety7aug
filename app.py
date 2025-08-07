from flask import Flask, render_template, Response
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import os

app = Flask(__name__)

# Load model
model = load_model('gender_detection.keras')
    
# Define classes
classes = ['man', 'woman']

# Load DNN face detector
deploy_path = "/Users/amalaithayan/Desktop/SAFETYWING/dnn_models/deploy.prototxt"
model_path = "/Users/amalaithayan/Desktop/SAFETYWING/dnn_models/res10_300x300_ssd_iter_140000.caffemodel"
face_detector = cv2.dnn.readNetFromCaffe(deploy_path, model_path)

def preprocess_face(face_crop):
    face_crop = cv2.resize(face_crop, (96, 96))
    face_crop = face_crop.astype("float") / 255.0
    face_crop = img_to_array(face_crop)
    face_crop = np.expand_dims(face_crop, axis=0)
    return face_crop

def generate_frames():
    # Use mobile camera stream instead of the laptop's camera
    ip_camera_url = "http://192.0.0.4:8080/video"  # Replace with your mobile camera's IP and port
    webcam = cv2.VideoCapture(ip_camera_url)

    while True:
        success, frame = webcam.read()
        if not success:
            break

        # Preprocess the frame for better lighting
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
        face_detector.setInput(blob)
        detections = face_detector.forward()

        (h, w) = frame.shape[:2]
        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            if confidence > 0.5:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")

                face_crop = frame[startY:endY, startX:endX]
                if face_crop.shape[0] < 10 or face_crop.shape[1] < 10:
                    continue

                face_crop = preprocess_face(face_crop)
                conf = model.predict(face_crop)[0]
                idx = np.argmax(conf)
                label = classes[idx]

                label_text = "{}: {:.2f}%".format(label, conf[idx] * 100)
                cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
                cv2.putText(frame, label_text, (startX, startY - 10 if startY - 10 > 10 else startY + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Encode frame to JPEG
        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('go.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# ✅ Bypass ngrok browser warning
@app.after_request
def add_headers(response):
    response.headers["ngrok-skip-browser-warning"] = "true"
    return response

if __name__ == '__main__':
    app.run(debug=True, port=5001)  # Ensure this port is available
