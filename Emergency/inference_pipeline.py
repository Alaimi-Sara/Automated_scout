"""
inference_pipeline.py
Pipeline webcam optimisé CPU — Model 1 (detector) + Model 2 (classifier)
Classes actives: person, fire, smoke  (fight ignoré)
"""

import cv2
import torch
import numpy as np
import time
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
from fusion_engine import process_camera_event

# ─── CONFIG ───────────────────────────────────────────────
DETECTOR_PATH   = Path("models/detector.pt")
CLASSIFIER_PATH = Path("models/classifier.pt")
CAMERA_ID       = 0
CAMERA_NAME     = "cam_1"
CONF_DETECTOR   = 0.45
CONF_CLASSIFIER = 0.55
FRAME_SKIP      = 6
ALERT_COOLDOWN  = 10
CAM_W, CAM_H    = 640, 480
IMGSZ           = 320

# Classes détecteur — fight (id=3) volontairement absent
DET_NAMES = {
    0: "person",
    1: "fire",
    2: "smoke",
    # 3: "fight" ← ignoré
}

# Classes classifier (pose)
CLS_NAMES = {
    0: "normal",
    1: "collapsed",
    2: "drowning",
}

COLORS = {
    "person":    (0, 200, 0),
    "fire":      (0, 0, 255),
    "smoke":     (160, 160, 160),
    "collapsed": (0, 0, 200),
    "drowning":  (255, 50, 50),
    "normal":    (0, 200, 0),
}
# ──────────────────────────────────────────────────────────


class ScoutPipeline:

    def __init__(self):
        print("="*50)
        print("🏕️  SCOUT SAFETY — INFERENCE PIPELINE")
        print("="*50)

        for path, name in [(DETECTOR_PATH, "detector.pt"),
                           (CLASSIFIER_PATH, "classifier.pt")]:
            if not path.exists():
                raise FileNotFoundError(
                    f"❌ {name} manquant dans models/\n"
                    f"   Télécharge depuis Drive → models/{name}"
                )

        print("📦 Loading models (CPU)...")
        self.detector   = YOLO(str(DETECTOR_PATH))
        self.classifier = YOLO(str(CLASSIFIER_PATH))

        # Warmup — évite freeze au 1er frame
        dummy = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
        self.detector(dummy, imgsz=IMGSZ, verbose=False)
        print("✅ Models loaded & warmed up")
        print(f"   Active classes: {list(DET_NAMES.values())} + pose classifier")

        self.last_alert    = {}
        self.fps           = 0.0
        self.last_annotated = None

    def should_alert(self, alert_type):
        now = time.time()
        if now - self.last_alert.get(alert_type, 0) > ALERT_COOLDOWN:
            self.last_alert[alert_type] = now
            return True
        return False

    def classify_person(self, frame, x1, y1, x2, y2):
        h, w = frame.shape[:2]
        px = int((x2 - x1) * 0.1)
        py = int((y2 - y1) * 0.1)
        x1 = max(0, x1 - px);  y1 = max(0, y1 - py)
        x2 = min(w, x2 + px);  y2 = min(h, y2 + py)
        if (x2 - x1) < 20 or (y2 - y1) < 20:
            return None
        crop = cv2.resize(frame[y1:y2, x1:x2], (224, 224))
        res  = self.classifier(crop, verbose=False)
        if res:
            probs  = res[0].probs.data.tolist()
            cls_id = int(np.argmax(probs))
            conf   = probs[cls_id]
            if conf >= CONF_CLASSIFIER:
                return CLS_NAMES.get(cls_id), conf
        return None

    def process_frame(self, frame):
        annotated    = frame.copy()
        person_count = 0
        detections   = []

        results = self.detector(
            frame,
            imgsz=IMGSZ,
            conf=CONF_DETECTOR,
            verbose=False
        )

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])

                # ← Ignore fight (class id 3) et tout inconnu
                if cls_id not in DET_NAMES:
                    continue

                conf         = float(box.conf[0])
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                class_name   = DET_NAMES[cls_id]
                color        = COLORS.get(class_name, (255,255,255))
                label        = f"{class_name} {conf:.0%}"

                if class_name == "person":
                    person_count += 1
                    pose = self.classify_person(frame, x1, y1, x2, y2)
                    if pose:
                        pose_name, pose_conf = pose
                        color = COLORS.get(pose_name, color)
                        label = f"{pose_name} {pose_conf:.0%}"
                        if pose_name in ["collapsed", "drowning"]:
                            if self.should_alert(pose_name):
                                process_camera_event({
                                    "camera_id":      CAMERA_NAME,
                                    "detection_type": pose_name,
                                    "confidence":     pose_conf,
                                    "person_count":   person_count,
                                })

                elif class_name in ["fire", "smoke"]:
                    if self.should_alert(class_name):
                        process_camera_event({
                            "camera_id":      CAMERA_NAME,
                            "detection_type": class_name,
                            "confidence":     conf,
                            "person_count":   person_count,
                        })

                # Draw bounding box
                cv2.rectangle(annotated, (x1,y1), (x2,y2), color, 2)
                lw = max(len(label) * 9, 80)
                cv2.rectangle(annotated, (x1, y1-22), (x1+lw, y1), color, -1)
                cv2.putText(annotated, label, (x1+3, y1-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 2)
                detections.append(class_name)

        # Crowd rule
        if person_count >= 8 and self.should_alert("crowd_danger"):
            process_camera_event({
                "camera_id":      CAMERA_NAME,
                "detection_type": "person",
                "confidence":     1.0,
                "person_count":   person_count,
            })

        self._draw_hud(annotated, person_count, detections)
        return annotated

    def _draw_hud(self, frame, person_count, detections):
        h, w = frame.shape[:2]

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (5,5), (250,100), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        cv2.putText(frame, "SCOUT SAFETY", (10,28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,220,255), 2)
        cv2.putText(frame, f"FPS: {self.fps:.1f}  Persons: {person_count}",
                    (10,55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        cv2.putText(frame, datetime.now().strftime("%H:%M:%S"),
                    (10,80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1)

        # Alert banner
        dangerous = [d for d in detections if d in ["fire", "smoke"]]
        if dangerous:
            cv2.rectangle(frame, (0, h-45), (w, h), (0,0,160), -1)
            cv2.putText(frame,
                        f"ALERTE: {', '.join(set(dangerous)).upper()}",
                        (10, h-12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, (255,255,255), 2)

    def run(self):
        cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print(f"❌ Impossible d'ouvrir la caméra {CAMERA_ID}")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        print(f"\n🎥 Camera ouverte ({CAM_W}x{CAM_H})")
        print("   Appuie sur 'q' ou Escape pour quitter\n")

        frame_idx  = 0
        t_last_fps = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Lecture frame échouée")
                break

            frame_idx += 1

            if frame_idx % FRAME_SKIP == 0:
                self.last_annotated = self.process_frame(frame)
                now = time.time()
                self.fps = FRAME_SKIP / max(now - t_last_fps, 0.001)
                t_last_fps = now

            display = self.last_annotated if self.last_annotated is not None else frame
            cv2.imshow("Scout Safety System", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

        cap.release()
        cv2.destroyAllWindows()
        print("👋 Pipeline arrêté")


if __name__ == "__main__":
    pipeline = ScoutPipeline()
    pipeline.run()