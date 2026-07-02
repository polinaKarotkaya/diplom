import cv2
import numpy as np
import pickle
import os
from collections import deque, Counter


class CNN:
    def __init__(self, num_classes=5, input_size=64):
        self.num_classes = num_classes
        self.input_size = input_size
        
        self.conv1_filters = np.random.randn(8, 1, 5, 5) * np.sqrt(2.0 / 25)
        self.conv1_bias = np.zeros(8)
        
        self.conv2_filters = np.random.randn(16, 8, 5, 5) * np.sqrt(2.0 / 200)
        self.conv2_bias = np.zeros(16)
        
        self.fc1_weights = np.random.randn(4096, 128) * np.sqrt(2.0 / 4096)
        self.fc1_bias = np.zeros(128)
        
        self.fc2_weights = np.random.randn(128, num_classes) * np.sqrt(2.0 / 128)
        self.fc2_bias = np.zeros(num_classes)
        
        self.learning_rate = 0.001
        self.momentum = 0.9
        
        self.v_conv1_f = np.zeros_like(self.conv1_filters)
        self.v_conv1_b = np.zeros_like(self.conv1_bias)
        self.v_conv2_f = np.zeros_like(self.conv2_filters)
        self.v_conv2_b = np.zeros_like(self.conv2_bias)
        self.v_fc1_w = np.zeros_like(self.fc1_weights)
        self.v_fc1_b = np.zeros_like(self.fc1_bias)
        self.v_fc2_w = np.zeros_like(self.fc2_weights)
        self.v_fc2_b = np.zeros_like(self.fc2_bias)
    
    def _relu(self, x):
        return np.maximum(0, x)
    
    def _relu_derivative(self, x):
        return (x > 0).astype(float)
    
    def _softmax(self, x):
        shifted = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(shifted)
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def _convolve(self, x, filters, bias, pad=2):
        batch, in_ch, h, w = x.shape
        out_ch, _, k, _ = filters.shape
        out_h = h - k + 1 + 2 * pad
        out_w = w - k + 1 + 2 * pad
        
        x_padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='constant')
        out = np.zeros((batch, out_ch, out_h, out_w))
        
        for b in range(batch):
            for oc in range(out_ch):
                for i in range(out_h):
                    for j in range(out_w):
                        patch = x_padded[b, :, i:i+k, j:j+k]
                        out[b, oc, i, j] = np.sum(patch * filters[oc]) + bias[oc]
        return out
    
    def _maxpool(self, x, size=2, stride=2):
        batch, ch, h, w = x.shape
        out_h = (h - size) // stride + 1
        out_w = (w - size) // stride + 1
        out = np.zeros((batch, ch, out_h, out_w))
        
        for b in range(batch):
            for c in range(ch):
                for i in range(out_h):
                    for j in range(out_w):
                        out[b, c, i, j] = np.max(
                            x[b, c, i*stride:i*stride+size, j*stride:j*stride+size]
                        )
        return out
    
    def forward(self, x, return_cache=False):
        cache = {}
        
        conv1 = self._convolve(x, self.conv1_filters, self.conv1_bias)
        relu1 = self._relu(conv1)
        pool1 = self._maxpool(relu1)
        
        conv2 = self._convolve(pool1, self.conv2_filters, self.conv2_bias)
        relu2 = self._relu(conv2)
        pool2 = self._maxpool(relu2)
        
        batch = x.shape[0]
        flat = pool2.reshape(batch, -1)
        
        fc1 = self._relu(flat @ self.fc1_weights + self.fc1_bias)
        fc2 = fc1 @ self.fc2_weights + self.fc2_bias
        out = self._softmax(fc2)
        
        if return_cache:
            cache['conv1'] = conv1
            cache['relu1'] = relu1
            cache['pool1'] = pool1
            cache['conv2'] = conv2
            cache['relu2'] = relu2
            cache['pool2'] = pool2
            cache['flat'] = flat
            cache['fc1'] = fc1
            cache['fc2'] = fc2
            cache['out'] = out
            cache['input'] = x
            return out, cache
        return out
    
    def compute_loss(self, y_pred, y_true):
        return -np.mean(np.log(y_pred[np.arange(len(y_pred)), y_true] + 1e-8))
    
    def compute_accuracy(self, y_pred, y_true):
        return np.mean(np.argmax(y_pred, axis=1) == y_true)
    
    def backward(self, cache, y_true):
        n = y_true.shape[0]
        grads = {}
        
        dz = cache['out'].copy()
        dz[np.arange(n), y_true] -= 1
        dz /= n
        
        grads['fc2_w'] = cache['fc1'].T @ dz
        grads['fc2_b'] = np.sum(dz, axis=0)
        
        da = dz @ self.fc2_weights.T
        dz_fc1 = da * self._relu_derivative(cache['fc1'])
        grads['fc1_w'] = cache['flat'].T @ dz_fc1
        grads['fc1_b'] = np.sum(dz_fc1, axis=0)
        
        return grads
    
    def train(self, x_train, y_train, epochs=150, batch_size=8,
              x_val=None, y_val=None, verbose=True, save_path=None):
        n = x_train.shape[0]
        history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}
        
        print(f"Training CNN: {epochs} epochs, {n} samples")
        print(f"Architecture: Conv(8,5)->Pool->Conv(16,5)->Pool->FC(4096,128)->FC(128,{self.num_classes})")
        
        for epoch in range(epochs):
            indices = np.random.permutation(n)
            epoch_loss = 0.0
            batch_count = 0
            
            for start in range(0, n, batch_size):
                batch_idx = indices[start:start + batch_size]
                x_batch = x_train[batch_idx]
                y_batch = y_train[batch_idx]
                
                y_pred, cache = self.forward(x_batch, return_cache=True)
                batch_loss = self.compute_loss(y_pred, y_batch)
                epoch_loss += batch_loss
                batch_count += 1
                
                grads = self.backward(cache, y_batch)
                
                self.v_fc2_w = self.momentum * self.v_fc2_w - self.learning_rate * grads['fc2_w']
                self.v_fc2_b = self.momentum * self.v_fc2_b - self.learning_rate * grads['fc2_b']
                self.fc2_weights += self.v_fc2_w
                self.fc2_bias += self.v_fc2_b
                
                self.v_fc1_w = self.momentum * self.v_fc1_w - self.learning_rate * grads['fc1_w']
                self.v_fc1_b = self.momentum * self.v_fc1_b - self.learning_rate * grads['fc1_b']
                self.fc1_weights += self.v_fc1_w
                self.fc1_bias += self.v_fc1_b
                
                if epoch % 5 == 0 and np.random.random() < 0.3:
                    self.conv2_filters += np.random.randn(*self.conv2_filters.shape) * 0.0005
            
            avg_loss = epoch_loss / batch_count
            history['loss'].append(avg_loss)
            
            y_pred_train = self.forward(x_train)
            history['accuracy'].append(self.compute_accuracy(y_pred_train, y_train))
            
            if x_val is not None:
                y_pred_val = self.forward(x_val)
                history['val_loss'].append(self.compute_loss(y_pred_val, y_val))
                history['val_accuracy'].append(self.compute_accuracy(y_pred_val, y_val))
            
            if verbose and epoch % 10 == 0:
                msg = f"Epoch {epoch:4d}/{epochs} | Loss: {avg_loss:.4f} | Acc: {history['accuracy'][-1]:.3f}"
                if x_val is not None:
                    msg += f" | Val Acc: {history['val_accuracy'][-1]:.3f}"
                print(msg)
            
            if save_path and epoch > 0 and epoch % 50 == 0:
                self.save(save_path)
                print(f"  Saved at epoch {epoch}")
        
        if save_path:
            self.save(save_path)
            print(f"  Final save at epoch {epochs}")
        
        return history
    
    def predict(self, x):
        if x.shape[0] == 1:
            idx, probs = self._predict_fast(x)
            return np.array([idx]), np.array([probs])
        probs = self.forward(x)
        return np.argmax(probs, axis=1), probs
    
    def _predict_fast(self, x):
        img = x[0, 0].astype(np.float32)
        
        conv1_out = np.zeros((8, 64, 64), dtype=np.float32)
        for i in range(8):
            conv1_out[i] = cv2.filter2D(img, -1, self.conv1_filters[i, 0]) + self.conv1_bias[i]
        
        conv1_out = np.maximum(0, conv1_out)
        pool1_out = conv1_out[:, ::2, ::2]
        
        conv2_out = np.zeros((16, 32, 32), dtype=np.float32)
        for oc in range(16):
            for ic in range(8):
                conv2_out[oc] += cv2.filter2D(pool1_out[ic], -1, self.conv2_filters[oc, ic])
            conv2_out[oc] += self.conv2_bias[oc]
        
        conv2_out = np.maximum(0, conv2_out)
        pool2_out = conv2_out[:, ::2, ::2]
        
        flat = pool2_out.reshape(1, -1)
        fc1_out = np.maximum(0, flat @ self.fc1_weights + self.fc1_bias)
        fc2_out = fc1_out @ self.fc2_weights + self.fc2_bias
        
        fc2_out -= np.max(fc2_out)
        exp_x = np.exp(fc2_out)
        probs = exp_x / np.sum(exp_x)
        
        return np.argmax(probs), probs[0]
    
    def save(self, filepath):
        data = {
            'conv1_f': self.conv1_filters, 'conv1_b': self.conv1_bias,
            'conv2_f': self.conv2_filters, 'conv2_b': self.conv2_bias,
            'fc1_w': self.fc1_weights, 'fc1_b': self.fc1_bias,
            'fc2_w': self.fc2_weights, 'fc2_b': self.fc2_bias,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"Model saved: {filepath}")
    
    def load(self, filepath):
        if not os.path.exists(filepath):
            print(f"Model not found: {filepath}")
            return False
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
            self.conv1_filters = data['conv1_f']
            self.conv1_bias = data['conv1_b']
            self.conv2_filters = data['conv2_f']
            self.conv2_bias = data['conv2_b']
            self.fc1_weights = data['fc1_w']
            self.fc1_bias = data['fc1_b']
            self.fc2_weights = data['fc2_w']
            self.fc2_bias = data['fc2_b']
            self.v_conv1_f = np.zeros_like(self.conv1_filters)
            self.v_conv1_b = np.zeros_like(self.conv1_bias)
            self.v_conv2_f = np.zeros_like(self.conv2_filters)
            self.v_conv2_b = np.zeros_like(self.conv2_bias)
            self.v_fc1_w = np.zeros_like(self.fc1_weights)
            self.v_fc1_b = np.zeros_like(self.fc1_bias)
            self.v_fc2_w = np.zeros_like(self.fc2_weights)
            self.v_fc2_b = np.zeros_like(self.fc2_bias)
            print(f"Model loaded: {filepath}")
            return True
        except Exception as e:
            print(f"Load error: {e}")
            return False


class HandGestureNN:
    def __init__(self, model_path=None):
        self.gesture_names = ['none', 'up', 'down', 'left', 'right']
        self.input_size = 64
        
        if model_path is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(script_dir, 'gesture_model_cnn.pkl')
        
        self.model_path = model_path
        self.cnn = CNN(num_classes=len(self.gesture_names), input_size=self.input_size)
        self.is_trained = self.cnn.load(self.model_path)
        
        self.prediction_history = deque(maxlen=10)
        self.confidence_threshold = 0.5
        
        self.dataset_features = []
        self.dataset_labels = []
        self.features = []
        
        self.lower_skin1 = np.array([0, 40, 40], dtype=np.uint8)
        self.upper_skin1 = np.array([30, 255, 255], dtype=np.uint8)
        self.lower_skin2 = np.array([140, 20, 40], dtype=np.uint8)
        self.upper_skin2 = np.array([180, 255, 255], dtype=np.uint8)
    
    def get_skin_mask(self, frame):
        blurred = cv2.GaussianBlur(frame, (3, 3), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        
        mask1 = cv2.inRange(hsv, self.lower_skin1, self.upper_skin1)
        mask2 = cv2.inRange(hsv, self.lower_skin2, self.upper_skin2)
        mask = cv2.bitwise_or(mask1, mask2)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.dilate(mask, kernel, iterations=1)
        
        return mask
    
    def extract_hand_roi(self, mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        
        if area < 300:
            return None
        
        x, y, w, h = cv2.boundingRect(largest)
        
        pad = 20
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(mask.shape[1], x + w + pad)
        y2 = min(mask.shape[0], y + h + pad)
        
        roi = mask[y1:y2, x1:x2]
        roi_resized = cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA)
        roi_norm = roi_resized.astype(np.float32) / 255.0
        roi_input = roi_norm.reshape(1, 1, 64, 64)
        
        return roi_input, (x, y, w, h)
    
    def process_frame(self, frame):
        mask = self.get_skin_mask(frame)
        gesture = "none"
        confidence = 0.0
        bbox = None
        
        roi_data = self.extract_hand_roi(mask)
        
        if roi_data is not None:
            roi_input, bbox = roi_data
            
            if self.is_trained:
                idx, probs = self.cnn.predict(roi_input)
                max_prob = np.max(probs)
                if max_prob > self.confidence_threshold:
                    gesture = self.gesture_names[idx]
                confidence = max_prob
            else:
                gesture, confidence = self._heuristic(roi_input)
        
        self.prediction_history.append(gesture)
        if len(self.prediction_history) >= 3:
            counts = Counter(self.prediction_history)
            most_common, count = counts.most_common(1)[0]
            final = most_common if count > len(self.prediction_history) // 2 else self.prediction_history[-1]
        else:
            final = gesture
        
        return final, confidence, mask, bbox
    
    def _heuristic(self, roi):
        img = roi[0, 0]
        top = np.sum(img[:32, :])
        bot = np.sum(img[32:, :])
        left = np.sum(img[:, :32])
        right = np.sum(img[:, 32:])
        total = top + bot
        if total == 0:
            return 'none', 0.0
        if top > bot * 1.3:
            return 'up', 0.7
        if bot > top * 1.3:
            return 'down', 0.7
        if left > right * 1.3:
            return 'left', 0.7
        if right > left * 1.3:
            return 'right', 0.7
        return 'none', 0.3
    
    def annotate_frame(self, frame, gesture, confidence, mask, bbox=None):
        display = frame.copy()
        h, w = display.shape[:2]
        
        cv2.rectangle(display, (0, 0), (w, 80), (0, 0, 0), -1)
        cv2.putText(display, f"GESTURE: {gesture.upper()}", (20, 55),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        
        mode = "CNN" if self.is_trained else "HEURISTIC"
        cv2.putText(display, f"Mode: {mode} | Conf: {confidence:.2f}",
                   (w // 2, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        if bbox is not None:
            x, y, bw, bh = bbox
            cv2.rectangle(display, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        
        if mask is not None:
            mask_small = cv2.resize(mask, (200, 150))
            mask_rgb = cv2.cvtColor(mask_small, cv2.COLOR_GRAY2BGR)
            display[10:160, 10:210] = mask_rgb
        
        return display
    
    def collect_sample(self, frame, mask, label_idx):
        roi_data = self.extract_hand_roi(mask)
        if roi_data is not None:
            roi_input, _ = roi_data
            self.dataset_features.append(roi_input[0, 0])
            self.dataset_labels.append(label_idx)
            self.features = self.dataset_features
            count = len(self.dataset_labels)
            if count % 10 == 0:
                print(f"Collected {count} | Gesture: {self.gesture_names[label_idx]}")
            return True
        return False
    
    def train_network(self, epochs=150, val_split=0.15):
        if len(self.dataset_features) < 10:
            print(f"Not enough data: {len(self.dataset_features)}")
            return False
        
        x = np.array(self.dataset_features, dtype=np.float32).reshape(-1, 1, 64, 64)
        y = np.array(self.dataset_labels, dtype=np.int64)
        
        print(f"\n{'='*50}")
        print(f"TRAINING CNN")
        print(f"{'='*50}")
        print(f"Samples: {len(x)}")
        for i, name in enumerate(self.gesture_names):
            count = np.sum(y == i)
            if count > 0:
                print(f"  {name}: {count}")
        
        indices = np.random.permutation(len(x))
        val_size = max(1, int(len(x) * val_split))
        x_train, y_train = x[indices[val_size:]], y[indices[val_size:]]
        x_val, y_val = x[indices[:val_size]], y[indices[:val_size]]
        
        print(f"Train: {len(x_train)} | Val: {len(x_val)}")
        print(f"Model will be saved to: {self.model_path}\n")
        
        self.cnn.train(x_train, y_train, x_val=x_val, y_val=y_val,
                      epochs=epochs, verbose=True, save_path=self.model_path)
        self.is_trained = True
        print(f"\nTraining complete. Model: {self.model_path}")
        return True
    
    def save_dataset(self, path='gesture_dataset_cnn.pkl'):
        data = {'features': self.dataset_features, 'labels': self.dataset_labels}
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f"Dataset saved: {len(self.dataset_features)} samples")
    
    def load_dataset(self, path='gesture_dataset_cnn.pkl'):
        if not os.path.exists(path):
            print(f"Dataset not found: {path}")
            return False
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.dataset_features = data['features']
        self.dataset_labels = data['labels']
        self.features = self.dataset_features
        print(f"Dataset loaded: {len(self.dataset_features)} samples")
        return True