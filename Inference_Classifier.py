import numpy as np
import cv2
import mediapipe as mp
import pickle
import pyttsx3
from threading import Thread

model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

engine = pyttsx3.init()
engine.setProperty('rate', 150)

def say_text(text):
    engine.say(text)
    engine.runAndWait()

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

word = ""
current_letter = ""
count_same_frame = 0
is_voice_on = True

print("Controls:")
print("  'q' = Quit")
print("  'c' = Clear word")
print("  'v' = Toggle voice on/off")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    H, W, _ = frame.shape
    data_aux = []
    x_ = []
    y_ = []

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    predicted_character = ""

    if results.multi_hand_landmarks:
        for hand_landmarkers in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarkers,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style(),
            )

        hand_landmarks = results.multi_hand_landmarks[0]
        x_coords = [hand_landmarks.landmark[i].x for i in range(len(hand_landmarks.landmark))]
        y_coords = [hand_landmarks.landmark[i].y for i in range(len(hand_landmarks.landmark))]

        for i in range(len(hand_landmarks.landmark)):
            data_aux.append(hand_landmarks.landmark[i].x - min(x_coords))
            data_aux.append(hand_landmarks.landmark[i].y - min(y_coords))
            data_aux.append(hand_landmarks.landmark[i].z)
            x_.append(hand_landmarks.landmark[i].x)
            y_.append(hand_landmarks.landmark[i].y)

        padding = 20
        x1 = max(0, int(min(x_) * W) - padding)
        y1 = max(0, int(min(y_) * H) - padding)
        x2 = min(W, int(max(x_) * W) + padding)
        y2 = min(H, int(max(y_) * H) + padding)

        prediction = model.predict([np.asarray(data_aux)])
        predicted_character = prediction[0].upper()

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
        cv2.putText(frame, predicted_character, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)

        if predicted_character == current_letter:
            count_same_frame += 1
        else:
            current_letter = predicted_character
            count_same_frame = 0

        if count_same_frame > 20:
            if predicted_character == 'SPACE':
                word += ' '
                if is_voice_on:
                    Thread(target=say_text, args=('space',)).start()
            elif predicted_character == 'NOTHING':
                pass
            elif len(predicted_character) == 1:
                word += predicted_character
                if is_voice_on:
                    Thread(target=say_text, args=(predicted_character,)).start()
            count_same_frame = 0

    else:
        current_letter = ""
        count_same_frame = 0

    blackboard = np.zeros((480, 640, 3), dtype=np.uint8)

    cv2.putText(blackboard, "ASL Sign Language Interpreter",
                (30, 50), cv2.FONT_HERSHEY_TRIPLEX, 0.8, (255, 0, 0))

    cv2.putText(blackboard, "Predicted: " + predicted_character,
                (30, 100), cv2.FONT_HERSHEY_TRIPLEX, 1, (255, 255, 0))

    cv2.putText(blackboard, "Word:",
                (30, 200), cv2.FONT_HERSHEY_TRIPLEX, 0.8, (150, 150, 255))

    # Handle long words — wrap text
    display_word = word[-20:] if len(word) > 20 else word
    cv2.putText(blackboard, display_word,
                (30, 260), cv2.FONT_HERSHEY_TRIPLEX, 1.5, (255, 255, 255))

    cv2.putText(blackboard, "q=Quit | c=Clear | v=Voice",
                (30, 440), cv2.FONT_HERSHEY_TRIPLEX, 0.6, (150, 150, 150))

    if is_voice_on:
        cv2.putText(blackboard, "Voice: ON",
                    (450, 400), cv2.FONT_HERSHEY_TRIPLEX, 0.7, (0, 255, 0))
    else:
        cv2.putText(blackboard, "Voice: OFF",
                    (450, 400), cv2.FONT_HERSHEY_TRIPLEX, 0.7, (0, 0, 255))

    frame_resized = cv2.resize(frame, (640, 480))
    res = np.hstack((frame_resized, blackboard))
    cv2.imshow("ASL Interpreter", res)

    keypress = cv2.waitKey(25)
    if keypress == ord('q'):
        break
    elif keypress == ord('c'):
        word = ""
        current_letter = ""
        count_same_frame = 0
    elif keypress == ord('v'):
        is_voice_on = not is_voice_on

cap.release()
cv2.destroyAllWindows()