# Emotion Detection using CNN

Real-time facial emotion detection using Convolutional Neural Networks trained on the FER2013 dataset.

##  Features
- 7 emotion classes: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
- Real-time webcam detection
- CNN architecture with 4 convolutional layers
- Trained on 28,709 images from FER2013 dataset

##  Dataset
Download FER2013 from Kaggle:
https://www.kaggle.com/datasets/msambare/fer2013

Extract to data/ folder with structure:
data/
  train/
  test/

##  Usage

### Train Model
python train_model.py

### Live Webcam Detection
python live_detection.py
Press 'q' to quit

### Test on Image
python test_model.py

##  Model Architecture
- 4 Conv2D layers (64, 128, 256, 512 filters)
- Batch Normalization after each conv layer
- MaxPooling2D and Dropout for regularization
- Dense layers: 512 → 7 (softmax output)
- Optimizer: Adam
- Loss: Categorical Crossentropy

##  Results
- Training accuracy: ~60%
- Model size: 21 MB
- Input: 48x48 grayscale images

##  Files
- train_model.py - Training script with data augmentation
- live_detection.py - Real-time webcam emotion detection
- test_model.py - Test model on static images
- models/emotion_model.h5 - Trained model weights (download separately)

##  Technologies Used
- TensorFlow/Keras
- OpenCV
- NumPy
- Matplotlib
