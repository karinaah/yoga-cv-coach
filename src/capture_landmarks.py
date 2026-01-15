import csv
import time
from pathlib import Path

import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = OUT_DIR / "webcam_landmarks.csv"

KEY_TO_LABEL = {
    "1": "Warrior2",
    "2": "DownwardDog",
    "3": "Chair",
    "0": "Neutral"
}

SAVE_EVERY_N_FRAMES = 3  # guarda ~10 fps si cámara es 30 fps

def write_header(writer):
    header = ["timestamp", "label"]
    for i in range(33):
        header += [f"lm{i}_x", f"lm{i}_y", f"lm{i}_z", f"lm{i}_v"]
    writer.writerow(header)

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("No pude abrir la cámara.")

    current_label = "Neutral"
    frame_count = 0
    file_exists = OUT_CSV.exists()

    with open(OUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            write_header(writer)

        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame_count += 1

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = pose.process(rgb)

                cv2.putText(frame, f"Label: {current_label}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                cv2.putText(frame,
                            "1:Warrior2  2:DownDog  3:Chair  0:Neutral  Q:quit",
                            (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

                if res.pose_landmarks:
                    mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

                    # autosave
                    if current_label != "Neutral" and frame_count % SAVE_EVERY_N_FRAMES == 0:
                        ts = time.time()
                        lm = res.pose_landmarks.landmark
                        row = [ts, current_label]
                        for i in range(33):
                            row += [lm[i].x, lm[i].y, lm[i].z, lm[i].visibility]
                        writer.writerow(row)

                cv2.imshow("Capture Landmarks", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break

                if chr(key) in KEY_TO_LABEL:
                    current_label = KEY_TO_LABEL[chr(key)]

    cap.release()
    cv2.destroyAllWindows()
    print(f"Datos guardados en: {OUT_CSV}")

if __name__ == "__main__":
    main()
