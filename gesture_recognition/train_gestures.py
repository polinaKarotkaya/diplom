import cv2
import numpy as np
from diploma import HandGestureNN


def collect_data():
    detector = HandGestureNN()
    
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return

    current_gesture = 0
    collecting = False
    
    print("=" * 60)
    print("TRAINING DATA COLLECTION")
    print("=" * 60)
    print("Keys:")
    print("  1 - UP")
    print("  2 - DOWN")
    print("  3 - LEFT")
    print("  4 - RIGHT")
    print("  0 - NONE")
    print("  SPACE - Start/Stop collection")
    print("  S - Save dataset")
    print("  L - Load dataset")
    print("  T - Train neural network")
    print("  Q - Quit")
    print("=" * 60)
    print("Click on the window to enable keyboard input")
    print()
    
    cv2.namedWindow('Training', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Training', 800, 600)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        mask = detector.get_skin_mask(frame)
        roi_data = detector.extract_hand_roi(mask)
        
        if roi_data is not None:
            _, (x, y, w, h) = roi_data
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            if collecting:
                detector.collect_sample(frame, mask, current_gesture)
        else:
            cv2.putText(frame, "No hand detected", (10, 400),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 90), (0, 0, 0), -1)
        cv2.putText(frame, f"Gesture: {detector.gesture_names[current_gesture]}",
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Collecting: {'YES' if collecting else 'NO'} | Total: {len(detector.features)}",
                   (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                   (0, 0, 255) if collecting else (200, 200, 200), 2)
        cv2.putText(frame, "1-4:gesture | SPACE:collect | S:save | T:train | Q:quit",
                   (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        if mask is not None:
            mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            mask_small = cv2.resize(mask_rgb, (200, 150))
            frame[10:160, 10:210] = mask_small
        
        cv2.imshow('Training', frame)
        
        key = cv2.waitKey(30) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord(' '):
            collecting = not collecting
            print(f"Collection: {'ON' if collecting else 'OFF'}")
        elif key == ord('s'):
            detector.save_dataset()
        elif key == ord('l'):
            detector.load_dataset()
        elif key == ord('t'):
            if len(detector.features) >= 10:
                print("Starting training...")
                detector.train_network(epochs=300)
            else:
                print(f"Not enough data: {len(detector.features)} (min 10)")
        elif key == ord('1'):
            current_gesture = 1
            print("Gesture: UP")
        elif key == ord('2'):
            current_gesture = 2
            print("Gesture: DOWN")
        elif key == ord('3'):
            current_gesture = 3
            print("Gesture: LEFT")
        elif key == ord('4'):
            current_gesture = 4
            print("Gesture: RIGHT")
        elif key == ord('0'):
            current_gesture = 0
            print("Gesture: NONE")
    
    cap.release()
    cv2.destroyAllWindows()
    print("Done")


if __name__ == "__main__":
    collect_data()