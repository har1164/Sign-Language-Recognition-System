import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Define signs you want to collect
labels = ["Hello", "Good", "Yes", "No", "Thanks"]
X, y = [], []

cap = cv2.VideoCapture(0)

print("Press 0-4 to select a sign (0=Hello, 1=Good, 2=Yes, 3=No, 4=Thanks). Press 'q' to quit.")

current_label = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.append(lm.x)
                landmarks.append(lm.y)

            if current_label is not None:
                X.append(landmarks)
                y.append(current_label)

    # Show current label
    if current_label is not None:
        cv2.putText(frame, f"Collecting: {labels[current_label]}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Collect Data", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):  # Quit
        break
    elif key in [ord('0'), ord('1'), ord('2'), ord('3'), ord('4')]:
        current_label = int(chr(key))
        print(f"➡ Now collecting data for: {labels[current_label]}")

cap.release()
cv2.destroyAllWindows()

# Save dataset
np.save("X.npy", np.array(X))
np.save("y.npy", np.array(y))

print("✅ Data saved as X.npy and y.npy")
