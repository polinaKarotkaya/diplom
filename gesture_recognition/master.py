#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import numpy as np
import smbus
import time
import traceback
import pickle
import os
from picamera2 import Picamera2
from collections import deque, Counter

# I2C settings
I2C_SLAVE_ADDRESS = 0x44
CONFIG_REGISTER = 1

# Response codes
class Response:
    INIT = 0x10
    OKAY = 0x4F
    BAD_ADDRESS = 0x71
    OUT_OF_SYNC = 0x72
    INVALID_CHAR = 0x73
    SOURCE_TOO_LARGE = 0x74
    UNVALIDATED = 0x75
    EMPTY_PAYLOAD = 0x76
    PAYLOAD_TOO_LARGE = 0x77
    UNKNOWN_ERROR = 0x78
    UP_RESPONSE = 0x52
    DOWN_RESPONSE = 0x53
    LEFT_RESPONSE = 0x54
    RIGHT_RESPONSE = 0x55
    HI_RESPONSE = 0x50
    BYE_RESPONSE = 0x51

class GestureDetector:
    def __init__(self):
        # I2C
        try:
            self.i2c_bus = smbus.SMBus(1)
            print("I2C connected")
        except Exception as e:
            print(f"I2C error: {e}")
            self.i2c_bus = None
        
        # Camera
        try:
            self.picam2 = Picamera2()
            config = self.picam2.create_preview_configuration(main={"size": (640, 480)})
            self.picam2.configure(config)
            self.picam2.start()
            time.sleep(2)
            print("Camera started")
        except Exception as e:
            print(f"Camera error: {e}")
            self.picam2 = None
        
        # CNN
        model_path = os.path.join(os.path.dirname(__file__), 'gesture_model_cnn.pkl')
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
        
        self.conv1_f = data['conv1_f']
        self.conv1_b = data['conv1_b']
        self.conv2_f = data['conv2_f']
        self.conv2_b = data['conv2_b']
        self.fc1_w = data['fc1_w']
        self.fc1_b = data['fc1_b']
        self.fc2_w = data['fc2_w']
        self.fc2_b = data['fc2_b']
        
        self.classes = ['none', 'up', 'down', 'left', 'right', 'stop']
        self.history = deque(maxlen=10)
        self.threshold = 0.5
        
        self.current_gesture = None
        self.gesture_confidence = 0
        self.min_confidence = 5
        
        self.low1 = np.array([0, 40, 40], dtype=np.uint8)
        self.high1 = np.array([30, 255, 255], dtype=np.uint8)
        self.low2 = np.array([140, 20, 40], dtype=np.uint8)
        self.high2 = np.array([180, 255, 255], dtype=np.uint8)
        
        print("CNN Gesture Detector started")

    def send_i2c_command(self, command):
        if self.i2c_bus is None:
            return False
        try:
            _payload = list(bytes(command, 'utf-8'))
            if len(_payload) > 32:
                return False
            self.i2c_bus.write_block_data(I2C_SLAVE_ADDRESS, CONFIG_REGISTER, _payload)
            self.i2c_bus.write_byte_data(I2C_SLAVE_ADDRESS, CONFIG_REGISTER, 0xff)
            _read_data = self.i2c_bus.read_byte_data(I2C_SLAVE_ADDRESS, CONFIG_REGISTER)
            return True
        
        except Exception as e:
            print(f'I2C error: {e}')
            return False

    def get_hand_mask(self, frame):
        blurred = cv2.GaussianBlur(frame, (3, 3), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, self.low1, self.high1)
        m2 = cv2.inRange(hsv, self.low2, self.high2)
        mask = cv2.bitwise_or(m1, m2)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.dilate(mask, kernel, iterations=1)
        return mask

    def extract_roi(self, mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 300:
            return None
        x, y, w, h = cv2.boundingRect(largest)
        pad = 20
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(mask.shape[1], x + w + pad)
        y2 = min(mask.shape[0], y + h + pad)
        roi = mask[y1:y2, x1:x2]
        roi = cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA)
        return roi.astype(np.float32) / 255.0, (x, y, w, h)

    def predict(self, roi):
        img = roi.reshape(1, 1, 64, 64)
        
        c1 = np.zeros((1, 8, 64, 64))
        for i in range(8):
            c1[0, i] = cv2.filter2D(img[0, 0], -1, self.conv1_f[i, 0]) + self.conv1_b[i]
        c1 = np.maximum(0, c1)
        p1 = c1[:, :, ::2, ::2]
        
        c2 = np.zeros((1, 16, 32, 32))
        for oc in range(16):
            for ic in range(8):
                c2[0, oc] += cv2.filter2D(p1[0, ic], -1, self.conv2_f[oc, ic])
            c2[0, oc] += self.conv2_b[oc]
        c2 = np.maximum(0, c2)
        p2 = c2[:, :, ::2, ::2]
        
        flat = p2.reshape(1, -1)
        fc1 = np.maximum(0, flat @ self.fc1_w + self.fc1_b)
        fc2 = fc1 @ self.fc2_w + self.fc2_b
        
        fc2 -= np.max(fc2)
        exp_x = np.exp(fc2)
        probs = exp_x / np.sum(exp_x)
        
        idx = np.argmax(probs)
        return self.classes[idx], probs[0][idx]

    def process_frame(self, frame):
        mask = self.get_hand_mask(frame)
        
        gesture = "none"
        confidence = 0.0
        bbox = None
        
        roi_data = self.extract_roi(mask)
        
        if roi_data is not None:
            roi, (x, y, w, h) = roi_data
            bbox = (x, y, w, h)
            gesture, confidence = self.predict(roi)
        
        self.history.append(gesture)
        if len(self.history) >= 3:
            counts = Counter(self.history)
            most_common, count = counts.most_common(1)[0]
            final = most_common if count > len(self.history) // 2 else self.history[-1]
        else:
            final = gesture
        
        is_stable = confidence > self.threshold and final != "none"
        
        return frame, mask, bbox, final, confidence, is_stable

    def run(self):
        previous_gesture = None
        gesture_start_time = None
        hold_time = 1.0
        
        while True:
            if self.picam2 is None:
                print("Camera not available")
                break
            
            frame = self.picam2.capture_array()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            frame = cv2.flip(frame, 1)
            
            processed_frame, mask, bbox, gesture, confidence, gesture_ready = self.process_frame(frame)
            
            current_time = time.time()
        
            if gesture != "none" and gesture_ready:
                if gesture == previous_gesture:
                    if gesture_start_time is None:
                        gesture_start_time = current_time
                    elif current_time - gesture_start_time >= hold_time:
                        self.send_i2c_command(gesture)
                        print(f"GESTURE SENT: {gesture.upper()} ({confidence:.2f})")
                        gesture_start_time = None
                else:
                    gesture_start_time = current_time
            else:
                gesture_start_time = None
        
            previous_gesture = gesture
            
            if bbox is not None:
                x, y, w, h = bbox
                cv2.rectangle(processed_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            
            if gesture == "none":
                pass
            
            
            
            if gesture_ready and gesture != previous_gesture:
                self.send_i2c_command(gesture)
                print(f"GESTURE: {gesture.upper()} ({confidence:.2f})")
                previous_gesture = gesture
            
            cv2.rectangle(processed_frame, (0, 0), (processed_frame.shape[1], 80), (0, 0, 0), -1)
            cv2.putText(processed_frame, f"GESTURE: {gesture.upper()}", (20, 55),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            
            if mask is not None:
                mask_resized = cv2.resize(mask, (200, 150))
                mask_rgb = cv2.cvtColor(mask_resized, cv2.COLOR_GRAY2BGR)
                processed_frame[10:160, 10:210] = mask_rgb
            
            cv2.imshow('CNN Gesture Detector', processed_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.send_i2c_command("stop")
        self.picam2.stop()
        cv2.destroyAllWindows()
        print("Stopped")

if __name__ == "__main__":
    detector = GestureDetector()
    detector.run()
