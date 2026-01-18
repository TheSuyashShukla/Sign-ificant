import cv2
import numpy as np
import math
import time
import os
from cvzone.HandTrackingModule import HandDetector

class DataCollector:
    def __init__(self, dataset_path="dataset"):
        self.dataset_path = dataset_path
        self.cap = None
        self.detector = HandDetector(maxHands=1)
        self.offset = 20
        self.imgSize = 300
        
    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        
    def stop_camera(self):
        if self.cap:
            self.cap.release()
            
    def get_frame(self):
        if not self.cap or not self.cap.isOpened():
            return None, None
        success, img = self.cap.read()
        if not success:
            return None, None
        return img
            
    def process_frame(self, img, save=False, class_name=None):
        if img is None:
            return None, None
            
        imgCopy = img.copy()
        hands, img = self.detector.findHands(img)
        imgWhite = None
        
        if hands:
            hand = hands[0]
            x, y, w, h = hand['bbox']
            
            imgWhite = np.ones((self.imgSize, self.imgSize, 3), np.uint8) * 255
            
            y1 = max(0, y - self.offset)
            y2 = min(img.shape[0], y + h + self.offset)
            x1 = max(0, x - self.offset)
            x2 = min(img.shape[1], x + w + self.offset)
            
            imgCrop = imgCopy[y1:y2, x1:x2]
            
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
                        
                    if save and class_name:
                        save_dir = os.path.join(self.dataset_path, class_name)
                        if not os.path.exists(save_dir):
                            os.makedirs(save_dir)
                        cv2.imwrite(f'{save_dir}/Image_{time.time()}.jpg', imgWhite)
                        
                except Exception as e:
                    print(f"Error processing frame: {e}")
                    
        return img, imgWhite
