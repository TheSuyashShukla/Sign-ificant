import cv2
import numpy as np
import tensorflow as tf
from cvzone.HandTrackingModule import HandDetector
import math
import pyttsx3
import threading
import os

class SignPredictor:
    def __init__(self, model_path="Models/custom_model.h5", labels_path="Models/labels.txt"):
        self.model_path = model_path
        self.labels_path = labels_path
        self.model = None
        self.labels = []
        self.detector = HandDetector(maxHands=1)
        self.offset = 20
        self.imgSize = 300
        
        # Text to speech
        try:
            self.engine = pyttsx3.init()
        except:
            print("TTS Init failed")
            self.engine = None
        
        # Sentence formation
        self.sentence = []
        self.last_char = None
        self.char_counter = 0
        self.threshold = 15 # frames to confirm character
        
        self.load_resources()

    def load_resources(self):
        if os.path.exists(self.model_path):
            try:
                self.model = tf.keras.models.load_model(self.model_path)
                print(f"Model loaded from {self.model_path}")
            except Exception as e:
                print(f"Error loading model: {e}")
                
        if os.path.exists(self.labels_path):
            with open(self.labels_path, "r") as f:
                raw_labels = f.read().splitlines()
                self.labels = []
                for line in raw_labels:
                    parts = line.strip().split()
                    if len(parts) > 1 and parts[0].isdigit():
                        self.labels.append(" ".join(parts[1:]))
                    else:
                         self.labels.append(line.strip())
            print(f"Labels loaded: {self.labels}")

    def predict(self, img):
        if self.model is None or not self.labels:
            return img, None

        imgOutput = img.copy()
        hands, img = self.detector.findHands(img, draw=True)
        prediction = None
        
        if hands:
            hand = hands[0]
            x, y, w, h = hand['bbox']
            
            imgWhite = np.ones((self.imgSize, self.imgSize, 3), np.uint8) * 255
            
            y1 = max(0, y - self.offset)
            y2 = min(img.shape[0], y + h + self.offset)
            x1 = max(0, x - self.offset)
            x2 = min(img.shape[1], x + w + self.offset)
            
            imgCrop = img[y1:y2, x1:x2]
            
            if imgCrop.size != 0:
                aspectRatio = h / w
                try:
                    if aspectRatio > 1:
                        k = self.imgSize / h
                        wCal = math.ceil(k * w)
                        imgResize = cv2.resize(imgCrop, (wCal, self.imgSize))
                        wGap = math.ceil((self.imgSize - wCal) / 2)
                        imgWhite[:, wGap:wCal + wGap] = imgResize
                    else:
                        k = self.imgSize / w
                        hCal = math.ceil(k * h)
                        imgResize = cv2.resize(imgCrop, (self.imgSize, hCal))
                        hGap = math.ceil((self.imgSize - hCal) / 2)
                        imgWhite[hGap:hCal + hGap, :] = imgResize
                        
                    # Normalize and Reshape for model
                    imgInput = imgWhite.reshape(1, self.imgSize, self.imgSize, 3) / 255.0
                    
                    predictions = self.model.predict(imgInput, verbose=0)
                    index = np.argmax(predictions)
                    confidence = predictions[0][index]
                    
                    if confidence > 0.7:
                        prediction = self.labels[index]
                        self.update_sentence(prediction)

                    # Draw on image
                    cv2.rectangle(imgOutput, (x - self.offset, y - self.offset),
                                  (x + w + self.offset, y + h + self.offset), (255, 0, 255), 4)
                    
                    label_text = self.labels[index] if index < len(self.labels) else "Unknown"
                    cv2.putText(imgOutput, f'{label_text} {int(confidence*100)}%', 
                                (x, y - 26), cv2.FONT_HERSHEY_COMPLEX, 1.7, (255, 255, 255), 2)
                
                except Exception as e:
                    # print(e) 
                    pass
                    
        return imgOutput, prediction

    def update_sentence(self, char):
        if char == self.last_char:
            self.char_counter += 1
        else:
            self.last_char = char
            self.char_counter = 0
            
        if self.char_counter > self.threshold:
            # Simple logic: avoid duplicates (A -> A) unless pause?
            if not self.sentence or self.sentence[-1] != char:
                 self.sentence.append(char)
            # Reset counter partially to avoid rapid fire
            self.char_counter = 0

    def get_sentence(self):
        return "".join(self.sentence)
    
    def backspace(self):
        if self.sentence:
            self.sentence.pop()
            
    def clear_sentence(self):
        self.sentence = []
        self.last_char = None

    def speak(self):
        text = self.get_sentence()
        if text and self.engine:
            threading.Thread(target=self._speak_thread, args=(text,)).start()
            
    def _speak_thread(self, text):
        try:
           self.engine.say(text)
           self.engine.runAndWait()
        except: pass
