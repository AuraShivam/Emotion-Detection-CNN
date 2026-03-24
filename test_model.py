import tensorflow as tf
from tensorflow.keras.models import load_model
import cv2
import numpy as np

model = load_model('models/emotion_model.h5')
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

img_path = 'test_image.jpg'
img = cv2.imread(img_path)

if img is None:
    print("ERROR: Image not found! Make sure test_image.jpg exists in the folder")
else:
    print(f"Image loaded! Size: {img.shape}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    print(f"Faces detected: {len(faces)}")
    
    if len(faces) == 0:
        print("No faces found! Try a clearer face photo")
        cv2.imshow('Original Image', img)
        cv2.waitKey(0)
    else:
        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            roi_gray = cv2.resize(roi_gray, (48, 48))
            roi = roi_gray.astype('float') / 255.0
            roi = np.expand_dims(roi, axis=0)
            roi = np.expand_dims(roi, axis=-1)
            
            prediction = model.predict(roi)
            emotion_label = emotions[np.argmax(prediction)]
            confidence = np.max(prediction) * 100
            
            print(f"Detected: {emotion_label} ({confidence:.1f}%)")
            
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(img, emotion_label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        cv2.imshow('Emotion Detection', img)
        cv2.waitKey(0)

cv2.destroyAllWindows()
