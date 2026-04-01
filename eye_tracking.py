import cv2
import mediapipe as mp
import numpy as np
import time

mp_face_mesh = mp.solutions.face_mesh

class EyeTracker:

    def __init__(self):
        self.blink_count = 0
        self.last_blink_time = time.time()
        self.eye_closed = False
        self.fixation_points = []
        self.start_time = time.time()

    def calculate_ear(self, eye):
        A = np.linalg.norm(eye[1] - eye[5])
        B = np.linalg.norm(eye[2] - eye[4])
        C = np.linalg.norm(eye[0] - eye[3])
        return (A + B) / (2.0 * C)

    def process(self):

        cap = cv2.VideoCapture(0)

        with mp_face_mesh.FaceMesh(refine_landmarks=True) as face_mesh:

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                results = face_mesh.process(rgb)

                if results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:

                        h, w, _ = frame.shape

                        # Eye landmarks
                        left_eye_idx = [33, 160, 158, 133, 153, 144]
                        right_eye_idx = [362, 385, 387, 263, 373, 380]

                        left_eye = []
                        for i in left_eye_idx:
                            x = int(face_landmarks.landmark[i].x * w)
                            y = int(face_landmarks.landmark[i].y * h)
                            left_eye.append(np.array([x, y]))

                        ear = self.calculate_ear(left_eye)

                        # Blink detection
                        if ear < 0.2:
                            if not self.eye_closed:
                                self.blink_count += 1
                                self.eye_closed = True
                        else:
                            self.eye_closed = False

                        # Fixation (center point)
                        cx = int(face_landmarks.landmark[468].x * w)
                        cy = int(face_landmarks.landmark[468].y * h)

                        self.fixation_points.append((cx, cy))

                        cv2.circle(frame, (cx, cy), 3, (0,255,0), -1)

                cv2.imshow("Eye Tracking", frame)

                if cv2.waitKey(1) & 0xFF == 27:
                    break

        cap.release()
        cv2.destroyAllWindows()

        return self.calculate_metrics()

    def calculate_metrics(self):

        duration = time.time() - self.start_time

        blink_rate = self.blink_count / duration

        if len(self.fixation_points) > 1:
            movements = [
                np.linalg.norm(np.array(self.fixation_points[i]) -
                               np.array(self.fixation_points[i-1]))
                for i in range(1, len(self.fixation_points))
            ]
            fixation = 1 / (np.std(movements) + 1)
            pursuit = np.mean(movements) / 50
        else:
            fixation = 0
            pursuit = 0

        fixation = min(fixation, 1)
        pursuit = min(pursuit, 1)

        iris_score = min(
            (fixation * 60) + (pursuit * 20) + (blink_rate * 2),
            100
        )

        return {
            "blinkRate": round(blink_rate,2),
            "fixation": round(fixation,2),
            "smoothPursuit": round(pursuit,2),
            "iris_score": round(iris_score,2)
        }