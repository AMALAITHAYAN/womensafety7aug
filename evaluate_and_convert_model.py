from tensorflow.keras.preprocessing.image import img_to_array 
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import os

# Load model
model = load_model('gender_detection.keras')

# Replace this with the IP address you got from IP Webcam
ip_webcam_url = 'http:192.0.0.4:8080/video'  # Change this to your actual IP Webcam URL

# Open IP Webcam
webcam = cv2.VideoCapture(ip_webcam_url)

# Define classes
classes = ['man', 'woman']

# Load DNN face detector with your specific paths
deploy_path = "/Users/amalaithayan/Desktop/SAFETYWING/dnn_models/deploy.prototxt"
model_path = "/Users/amalaithayan/Desktop/SAFETYWING/dnn_models/res10_300x300_ssd_iter_140000.caffemodel"

face_detector = cv2.dnn.readNetFromCaffe(deploy_path, model_path)

# Initialize variables
detected_faces = {}
current_face_id = 0
confidence_threshold = 0.5  # Lower threshold to detect partial faces

# Directory to save snapshots
snapshot_dir = '/Users/amalaithayan/Desktop/Gender-Detection-master/snapshots'
os.makedirs(snapshot_dir, exist_ok=True)

# Function to check if a face is already detected
def is_same_face(existing_faces, new_face, threshold=50):
    for face_id, face_data in existing_faces.items():
        if np.linalg.norm(np.array(face_data['position']) - np.array(new_face)) < threshold:
            return face_id
    return None

# Function to preprocess images for better lighting conditions
def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    equalized = cv2.equalizeHist(gray)
    gamma = 1.2
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    gamma_corrected = cv2.LUT(equalized, table)
    return cv2.cvtColor(gamma_corrected, cv2.COLOR_GRAY2BGR)

# Function to preprocess face for gender detection model
def preprocess_face(face_crop):
    face_crop = cv2.resize(face_crop, (96, 96))
    face_crop = face_crop.astype("float") / 255.0
    face_crop = img_to_array(face_crop)
    face_crop = np.expand_dims(face_crop, axis=0)
    return face_crop

# Loop through frames
while webcam.isOpened():
    # Read frame from IP Webcam
    status, frame = webcam.read()
    if not status:
        print("Failed to capture image")
        break

    # Preprocess the frame for better lighting
    frame = preprocess_image(frame)
    
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    face_detector.setInput(blob)
    detections = face_detector.forward()

    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > confidence_threshold:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            new_face_position = (startX, startY, endX, endY)

            # Check if the face is already detected
            face_id = is_same_face(detected_faces, new_face_position)

            if face_id is None:
                face_id = current_face_id
                current_face_id += 1

                # Crop the detected face region
                face_crop = frame[startY:endY, startX:endX]

                if face_crop.shape[0] < 10 or face_crop.shape[1] < 10:
                    continue

                # Preprocess for gender detection model
                face_crop = preprocess_face(face_crop)

                # Apply gender detection on face
                conf = model.predict(face_crop)[0]

                # Get label with max accuracy
                idx = np.argmax(conf)
                label = classes[idx]

                # Store detected face data
                detected_faces[face_id] = {
                    'position': new_face_position,
                    'label': label
                }

                # Save snapshot with original scaling
                snapshot_filename = os.path.join(snapshot_dir, f'face_{face_id}.jpg')
                cv2.imwrite(snapshot_filename, frame[startY:endY, startX:endX])

            else:
                label = detected_faces[face_id]['label']

            label_text = "{}: {:.2f}%".format(label, conf[idx] * 100)

            Y = startY - 10 if startY - 10 > 10 else startY + 10

            # Draw rectangle and label
            cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
            cv2.putText(frame, label_text, (startX, Y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Display output
    cv2.imshow("Gender Detection", frame)

    # Press "Q" to stop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
webcam.release()
cv2.destroyAllWindows()
