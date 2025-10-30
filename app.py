# app.py
import cv2
from hand_detect import HandDetector

def main():
    print("Starting hand detection...")
    cap = cv2.VideoCapture(0)  # Open default webcam
    if not cap.isOpened():
        print("Error: Cannot access webcam")
        return

    detector = HandDetector()

    while True:
        success, img = cap.read()
        if not success:
            print("Failed to read from webcam")
            break

        img = detector.findHands(img)
        cv2.imshow("Hand Detection", img)

        if cv2.waitKey(1) & 0xFF == ord('q'):  # Press 'q' to quit
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Hand detection stopped.")

if __name__ == "__main__":
    main()
