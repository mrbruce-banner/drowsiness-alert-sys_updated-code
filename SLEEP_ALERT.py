import cv2
import mediapipe as mp
import numpy as np
import sqlite3
from datetime import datetime
import winsound  


EAR_THRESHOLD = 0.25
CLOSED_EYE_FRAMES = 20
DB_FILE = "events.db"


LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

eyes_closed = False
start_time = None


mp_face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
mp_drawing = mp.solutions.drawing_utils


def init_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS event_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            start_time TEXT,
            end_time TEXT
        )
    ''')
    conn.commit()
    conn.close()

def log_event(start, end):
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO event_logs (start_time, end_time) VALUES (?, ?)", (start, end))
    conn.commit()
    conn.close()


def calculate_ear(eye_points, landmarks):
    A = np.linalg.norm(np.array(landmarks[eye_points[1]]) - np.array(landmarks[eye_points[5]]))
    B = np.linalg.norm(np.array(landmarks[eye_points[2]]) - np.array(landmarks[eye_points[4]]))
    C = np.linalg.norm(np.array(landmarks[eye_points[0]]) - np.array(landmarks[eye_points[3]]))
    return (A + B) / (2.0 * C)


def main():
    global eyes_closed, start_time

    init_db()
    cap = cv2.VideoCapture(0)   
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Failed to grab frame.")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) 
        result = mp_face_mesh.process(rgb_frame)
        landmarks = {}

        if result.multi_face_landmarks:
            for face_landmarks in result.multi_face_landmarks:
                h, w, _ = frame.shape
                for idx, landmark in enumerate(face_landmarks.landmark):
                    x, y = int(landmark.x * w), int(landmark.y * h)
                    landmarks[idx] = (x, y)

                for eye in [LEFT_EYE, RIGHT_EYE]:
                    for point in eye:
                        if point in landmarks:
                            cv2.circle(frame, landmarks[point], 2, (0, 255, 0), -1)  
                left_ear = calculate_ear(LEFT_EYE, landmarks)
                right_ear = calculate_ear(RIGHT_EYE, landmarks)
                avg_ear = (left_ear + right_ear) / 2.0

                if avg_ear < EAR_THRESHOLD:
                    frame_count += 1
                    if frame_count >= CLOSED_EYE_FRAMES:
                        cv2.putText(frame, "😴 DROWSINESS ALERT!", (50, 100),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)  
                        winsound.Beep(1000, 500)

                        if not eyes_closed:
                            eyes_closed = True
                            start_time = datetime.now().strftime('%Y-%m-%d %I:%M:%S %p')
                            print(f"🛑 Eyes closed at: {start_time}")

                else:
                    if eyes_closed:
                        eyes_closed = False
                        end_time = datetime.now().strftime('%Y-%m-%d %I:%M:%S %p')
                        print(f"✅ Eyes opened at: {end_time}")
                        if start_time:
                            log_event(start_time, end_time)

                    frame_count = 0

        cv2.imshow("Drowsiness Detection System", frame)  

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("📴 Exiting...")
            break

    cap.release()
    cv2.destroyAllWindows()  


if __name__ == "__main__":
    main()
