import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time

# Funcția pentru a calcula degetele ridicate
def get_raised_fingers(hand_landmarks):
    fingers = []
    
    # 1. Degetul Mare (Thumb)
    # Verificăm dacă vârful (4) este la stânga/dreapta punctului (3)
    if hand_landmarks[4].x < hand_landmarks[3].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # 2. Celelalte 4 degete (Arătător, Mijlociu, Inelar, Mic)
    tip_ids = [8, 12, 16, 20]
    pip_ids = [6, 10, 14, 18]
    
    for i in range(4):
        if hand_landmarks[tip_ids[i]].y < hand_landmarks[pip_ids[i]].y:
            fingers.append(1)
        else:
            fingers.append(0)
            
    return fingers

# Variabile globale pentru rezultat
DETECTION_RESULT = None

def save_result(result: vision.HandLandmarkerResult, unused_output_image: mp.Image, timestamp_ms: int):
    global DETECTION_RESULT
    DETECTION_RESULT = result

# Inițializare MediaPipe Hand Landmarker
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.LIVE_STREAM,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    result_callback=save_result
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    image = cv2.flip(image, 1)  # Oglindim imaginea ca să fie mai natural
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

    # Run hand landmarker
    detector.detect_async(mp_image, time.time_ns() // 1_000_000)

    if DETECTION_RESULT and DETECTION_RESULT.hand_landmarks:
        for hand_landmarks in DETECTION_RESULT.hand_landmarks:
            # Calculăm degetele ridicate
            raised = get_raised_fingers(hand_landmarks)
            print(f"Degete ridicate: {raised}")

    cv2.imshow('Hand Tracking', image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

detector.close()
cap.release()
cv2.destroyAllWindows()