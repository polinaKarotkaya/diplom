import cv2
from diploma import HandGestureNN


def main():
    detector = HandGestureNN()
    
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print(f"Status: {'CNN LOADED' if detector.is_trained else 'NO MODEL (heuristic)'}")
    print("Press Q to quit")
    
    cv2.namedWindow('Gesture Recognition', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Gesture Recognition', 800, 600)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        gesture, confidence, mask, bbox = detector.process_frame(frame)
        display = detector.annotate_frame(frame, gesture, confidence, mask, bbox)
        
        cv2.imshow('Gesture Recognition', display)
        
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()