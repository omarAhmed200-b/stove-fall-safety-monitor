import cv2
import time
import torch
import argparse
import numpy as np

from pathlib import Path
from collections import deque, defaultdict
from ultralytics import YOLO, YOLOWorld
from ultralytics.nn import text_model


# ==========================================
# LOCAL MODEL PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

STOVE_MODEL = ROOT / "Models" / "yolov8s-worldv2.pt"
POSE_MODEL = ROOT / "Models" / "yolov8n-pose.pt"
CLIP_MODEL = ROOT / "Models" / "clip" / "ViT-B-32.pt"

# YOLO-World's text encoder uses Ultralytics' weight directory. Keep that
# cache inside this project so the local CLIP asset is reused offline.
text_model.WEIGHTS_DIR = ROOT / "Models"

STOVE_CLASSES = [
    "gas stove",
    "gas cooker",
    "electric stove",
    "cooktop",
    "oven",
    
]

GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
RED = (0, 0, 255)
BLUE = (255, 180, 0)
GRAY = (180, 180, 180)


# ==========================================
# FALL DETECTOR
# ==========================================

class FallDetector:

    def __init__(self):
        self.tracks = {}

    def update(self, track_id, bbox, hip, angle, now):

        if track_id is None:
            return False

        state = self.tracks.setdefault(track_id, {
            "history": deque(),
            "candidate": None,
            "fallen": False,
            "recovery": None,
            "last_seen": now
        })

        if now - state["last_seen"] > 0.5:
            state["history"].clear()
            state["candidate"] = None
            state["recovery"] = None

        state["last_seen"] = now

        if hip is None or angle is None:
            state["candidate"] = None
            state["recovery"] = None
            return state["fallen"]

        x1, y1, x2, y2 = bbox

        width = max(x2 - x1, 1)
        height = max(y2 - y1, 1)

        aspect = width / height

        upright = angle < 35 and aspect < 0.85

        lying = (
            (angle >= 55 and aspect >= 0.85)
            or
            (angle >= 40 and aspect >= 1.25)
        )

        history = state["history"]

        while history and now - history[0][0] > 1.2:
            history.popleft()

        sudden_drop = False

        for old_time, old_hip, old_height in history:

            hip_drop = (
                hip[1] - old_hip
            ) / max(old_height, 1)

            shrink = height / max(old_height, 1)

            if hip_drop >= 0.18 or shrink <= 0.65:
                sudden_drop = True
                break

        if upright:
            history.append(
                (now, hip[1], height)
            )

        if not state["fallen"]:

            if lying:

                if sudden_drop and state["candidate"] is None:
                    state["candidate"] = now

                if state["candidate"] is not None:

                    if now - state["candidate"] >= 0.35:

                        state["fallen"] = True
                        state["candidate"] = None

            else:
                state["candidate"] = None

        if state["fallen"]:

            if upright:

                if state["recovery"] is None:
                    state["recovery"] = now

                elif now - state["recovery"] >= 0.7:

                    state["fallen"] = False
                    state["recovery"] = None
                    history.clear()

            else:
                state["recovery"] = None

        return state["fallen"]

    def prune(self, now):

        for track_id in list(self.tracks):

            if now - self.tracks[track_id]["last_seen"] > 3:
                del self.tracks[track_id]


# ==========================================
# POSE ANALYSIS
# ==========================================

def analyze_pose(kp, conf, bbox):

    x1, y1, x2, y2 = bbox

    width = max(x2 - x1, 1)
    height = max(y2 - y1, 1)

    aspect = width / height

    def valid_points(indices):

        if kp is None or conf is None:
            return []

        return [
            kp[i]
            for i in indices
            if conf[i] >= 0.4
            and np.all(np.isfinite(kp[i]))
            and kp[i][0] > 0
            and kp[i][1] > 0
        ]

    shoulders = valid_points([5, 6])
    hips = valid_points([11, 12])
    ankles = valid_points([15, 16])

    shoulder = (
        np.mean(shoulders, axis=0)
        if shoulders else None
    )

    hip = (
        np.mean(hips, axis=0)
        if hips else None
    )

    angle = None

    if shoulder is not None and hip is not None:

        dx = abs(shoulder[0] - hip[0])
        dy = abs(shoulder[1] - hip[1])

        if np.hypot(dx, dy) > 5:

            angle = float(np.degrees(
                np.arctan2(dx, dy + 1e-6)
            ))

    lying = angle is not None and (
        (angle >= 55 and aspect >= 0.85)
        or
        (angle >= 40 and aspect >= 1.25)
    )

    # Ground position
    ground_points = [
        tuple(map(int, p)) for p in ankles
    ]

    if not ground_points:

        ground_points = [
            (int((x1 + x2) / 2), int(y2))
        ]

    # Check more body points when lying
    body_points = list(ground_points)

    if lying:

        if hip is not None:
            body_points.append(tuple(map(int, hip)))

        if shoulder is not None:
            body_points.append(tuple(map(int, shoulder)))

    return {
        "hip": hip,
        "angle": angle,
        "aspect": aspect,
        "lying": lying,
        "ground_points": ground_points,
        "body_points": body_points
    }


# ==========================================
# AUTOMATIC DANGER ZONES
# ==========================================

def generate_zones(bbox, shape, args):

    x1, y1, x2, y2 = bbox

    frame_h, frame_w = shape[:2]

    width = max(x2 - x1, 1)
    height = max(y2 - y1, 1)

    top = y2 - height * 0.30

    def polygon(depth, extra_margin):

        bottom = y2 + height * depth

        p = np.array([
            [
                x1 - width * args.margin,
                top
            ],
            [
                x2 + width * args.margin,
                top
            ],
            [
                x2 + width * (args.margin + extra_margin),
                bottom
            ],
            [
                x1 - width * (args.margin + extra_margin),
                bottom
            ]
        ], dtype=np.float32)

        p[:, 0] = np.clip(
            p[:, 0], 0, frame_w - 1
        )

        p[:, 1] = np.clip(
            p[:, 1], 0, frame_h - 1
        )

        return p.astype(np.int32)

    danger = polygon(args.danger_depth, 0.20)

    warning = polygon(args.warning_depth, 0.65)

    if (
        cv2.contourArea(danger) < 100
        or cv2.contourArea(warning) < 100
    ):
        return None, None

    return danger, warning


# ==========================================
# STOVE DETECTION
# ==========================================

def detect_stoves(frame, model, device, args):

    result = model.predict(
        frame,
        conf=args.stove_conf,
        imgsz=args.imgsz,
        iou=0.60,
        device=device,
        agnostic_nms=True,
        verbose=False
    )[0]

    candidates = []

    if result.boxes is None:
        return []

    frame_h, frame_w = frame.shape[:2]

    frame_area = frame_h * frame_w

    # Collect all valid detections

    for box in result.boxes:

        bbox = box.xyxy[0].cpu().numpy().astype(int)

        x1, y1, x2, y2 = bbox

        width = max(x2 - x1, 1)
        height = max(y2 - y1, 1)

        area = width * height

        confidence = float(box.conf.item())

        cls = int(box.cls.item())

        label = result.names[cls]

        print(
            f"[RAW] {label} | "
            f"conf={confidence:.2f} | "
            f"bbox={bbox.tolist()}"
        )

        if area < frame_area * 0.002:
            continue

        # Prefer large appliances near floor level

        score = (
            0.55 * (y2 / frame_h)
            + 0.25 * confidence
            + 0.20 * np.sqrt(area / frame_area)
        )

        candidates.append({
            "bbox": bbox,
            "label": label,
            "confidence": confidence,
            "score": score
        })

    if not candidates:

        print("[INFO] No stove candidates found")

        return []

    # Choose the main lower appliance

    anchor = max(
        candidates,
        key=lambda item: item["score"]
    )

    ax1, ay1, ax2, ay2 = anchor["bbox"]

    aw = max(ax2 - ax1, 1)
    ah = max(ay2 - ay1, 1)

    merged = [anchor]

    # Merge nearby parts of the same appliance

    for item in candidates:

        if item is anchor:
            continue

        x1, y1, x2, y2 = item["bbox"]

        width = max(x2 - x1, 1)

        overlap_x = max(
            0,
            min(ax2, x2) - max(ax1, x1)
        )

        overlap_ratio = overlap_x / min(
            aw, width
        )

        vertical_gap = max(
            0,
            ay1 - y2,
            y1 - ay2
        )

        same_appliance = (
            overlap_ratio >= 0.30
            and vertical_gap <= ah * 0.12
            and y1 >= ay1 - ah * 0.85
            and y2 <= ay2 + ah * 0.15
        )

        if same_appliance:
            merged.append(item)

    # Generate one combined bounding box

    all_boxes = np.array([
        item["bbox"]
        for item in merged
    ])

    final_bbox = np.array([
        all_boxes[:, 0].min(),
        all_boxes[:, 1].min(),
        all_boxes[:, 2].max(),
        all_boxes[:, 3].max()
    ], dtype=np.int32)

    confidence = max(
        item["confidence"]
        for item in merged
    )

    # Generate zones only once

    danger, warning = generate_zones(
        final_bbox,
        frame.shape,
        args
    )

    if danger is None:
        return []

    print(f"[INFO] Raw detections: {len(candidates)}")
    print(f"[INFO] Merged parts: {len(merged)}")
    print(f"[INFO] Final stove bbox: {final_bbox.tolist()}")

    return [{
        "bbox": final_bbox,
        "label": "STOVE",
        "confidence": confidence,
        "danger": danger,
        "warning": warning
    }]


# ==========================================
# PROXIMITY DETECTION
# ==========================================

def point_inside(point, polygon):

    return cv2.pointPolygonTest(
        polygon,
        (float(point[0]), float(point[1])),
        False
    ) >= 0


def proximity_risk(points, stoves):

    if not stoves:
        return -1

    risk = 0

    for stove in stoves:

        for point in points:

            if point_inside(point, stove["danger"]):
                return 2

            if point_inside(point, stove["warning"]):
                risk = max(risk, 1)

    return risk


# ==========================================
# DECISION ENGINE
# ==========================================

def hand_proximity_risk(kp, conf, stoves):

    if kp is None or conf is None or not stoves:
        return 0

    risk = 0

    for stove in stoves:

        x1, y1, x2, y2 = stove["bbox"]

        w = max(x2 - x1, 1)
        h = max(y2 - y1, 1)

        surface_bottom = y1 + 0.45 * h

        for index in [9, 10]:

            if conf[index] < 0.4:
                continue

            x, y = kp[index]

            if not np.isfinite([x, y]).all():
                continue

            if x <= 0 or y <= 0:
                continue

            dx = max(x1 - x, 0, x - x2)

            dy = max(y1 - y, 0, y - surface_bottom)

            distance = np.hypot(dx, dy) / w

            if distance <= 0.06:
                return 2

            if distance <= 0.15:
                risk = max(risk, 1)

    return risk


def decision(fallen, lying, risk):

    if fallen and risk >= 1:
        return 5, "CRITICAL: FALL NEAR STOVE", RED

    if fallen:
        return 4, "FALL DETECTED", RED

    if lying and risk >= 1:
        return 4, "DANGER: LYING NEAR STOVE", RED

    if risk == 2:
        return 3, "STOVE DANGER", RED

    if lying:
        return 2, "POSSIBLE FALL POSTURE", YELLOW

    if risk == 1:
        return 1, "WARNING: NEAR STOVE", YELLOW

    if risk == -1:
        return 0, "STOVE NOT FOUND - UNKNOWN", GRAY

    return 0, "SAFE", GREEN


# ==========================================
# DRAW STOVE AND ZONES
# ==========================================

def draw_zones(frame, stoves):

    overlay = frame.copy()

    for stove in stoves:

        cv2.fillPoly(
            overlay,
            [stove["warning"]],
            YELLOW
        )

        cv2.fillPoly(
            overlay,
            [stove["danger"]],
            RED
        )

    frame = cv2.addWeighted(
        overlay, 0.25,
        frame, 0.75,
        0
    )

    for stove in stoves:

        cv2.polylines(
            frame,
            [stove["warning"]],
            True, YELLOW, 2
        )

        cv2.polylines(
            frame,
            [stove["danger"]],
            True, RED, 2
        )

        x1, y1, x2, y2 = stove["bbox"]

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            BLUE,
            2
        )

        label = (
            f'{stove["label"]} '
            f'{stove["confidence"]:.2f}'
        )

        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, BLUE, 2
        )

        for name, polygon, color in [
            ("WARNING ZONE", stove["warning"], YELLOW),
            ("DANGER ZONE", stove["danger"], RED)
        ]:

            position = tuple(
                polygon.mean(axis=0).astype(int)
            )

            cv2.putText(
                frame,
                name,
                position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45, color, 1
            )

    return frame


# ==========================================
# SAFETY MONITOR
# ==========================================

class SafetyMonitor:

    def __init__(self, args):

        self.args = args

        self.device = (
            0 if torch.cuda.is_available()
            else "cpu"
        )

        print(f"Using device: {self.device}")

        # Prevent unnecessary YOLO downloads

        for path in [STOVE_MODEL, POSE_MODEL]:

            if not path.is_file():

                raise FileNotFoundError(
                    f"Missing local model: {path}"
                )

        if (
            not CLIP_MODEL.is_file()
            or CLIP_MODEL.stat().st_size < 300 * 1024 * 1024
        ):

            raise RuntimeError(
                f"Missing or incomplete CLIP: {CLIP_MODEL}"
            )

        print("[INFO] Loading local stove model...")

        self.stove_model = YOLOWorld(
            str(STOVE_MODEL)
        )

        self.stove_model.set_classes(
            STOVE_CLASSES
        )

        print("[INFO] Loading local pose model...")

        self.pose_model = YOLO(
            str(POSE_MODEL)
        )

        self.fall_detector = FallDetector()

        self.stoves = []

        self.history = defaultdict(
            lambda: deque(maxlen=40)
        )

        self.previous_alerts = {}

        self.last_seen = {}

        self.last_scan = -float("inf")

        self.fps = 0.0

        print("[INFO] Models loaded successfully")

    def alert(self, track_id, level, status, now):

        previous = self.previous_alerts.get(track_id)

        current = (level, status)

        if level > 0 and previous != current:

            print(
                f"[ALERT] Person {track_id}: {status}",
                flush=True
            )

            print("\a", end="", flush=True)

        self.previous_alerts[track_id] = current

        self.last_seen[track_id] = now

    def process(self, frame, now, static=False):

        start = time.perf_counter()

        # ==================================
        # 1. Stove Detection
        # ==================================

        if static or (
            not self.stoves
            and now - self.last_scan >= 1.0
        ):

            self.stoves = detect_stoves(
                frame,
                self.stove_model,
                self.device,
                self.args
            )

            self.last_scan = now

        # ==================================
        # 2. Person Detection and Tracking
        # ==================================

        kwargs = {
            "conf": self.args.person_conf,
            "imgsz": self.args.imgsz,
            "device": self.device,
            "verbose": False
        }

        if static:

            result = self.pose_model.predict(
                frame,
                **kwargs
            )[0]

        else:

            result = self.pose_model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                **kwargs
            )[0]

        display = result.plot(
            boxes=False,
            labels=False
        )

        display = draw_zones(
            display,
            self.stoves
        )

        self.fall_detector.prune(now)

        statuses = []

        boxes = result.boxes

        if boxes is not None and len(boxes):

            bboxes = boxes.xyxy.cpu().numpy()

            ids = (
                boxes.id.int().cpu().tolist()
                if boxes.id is not None
                else [None] * len(boxes)
            )

            keypoints = None
            confidence = None

            if result.keypoints is not None:

                keypoints = (
                    result.keypoints.xy.cpu().numpy()
                )

                if result.keypoints.conf is not None:

                    confidence = (
                        result.keypoints.conf
                        .cpu().numpy()
                    )

            # ==============================
            # 3. Analyze Each Person
            # ==============================

            for i, bbox in enumerate(bboxes):

                track_id = ids[i]

                kp = (
                    keypoints[i]
                    if keypoints is not None
                    else None
                )

                conf = (
                    confidence[i]
                    if confidence is not None
                    else None
                )

                pose = analyze_pose(
                    kp, conf, bbox
                )

                # ==========================
                # 4. Fall Detection
                # ==========================

                fallen = False

                if not static:

                    fallen = self.fall_detector.update(
                        track_id,
                        bbox,
                        pose["hip"],
                        pose["angle"],
                        now
                    )

                # ==========================
                # 5. Stove Proximity
                # ==========================

                ground_risk = proximity_risk(
                    pose["body_points"],
                    self.stoves
                )

                hand_risk = hand_proximity_risk(
                    kp,
                    conf,
                    self.stoves
                )

                risk = (
                    max(ground_risk, hand_risk)
                    if self.stoves else -1
                )

                # ==========================
                # 6. Combined Decision
                # ==========================

                level, status, color = decision(
                    fallen,
                    pose["lying"],
                    risk
                )

                if hand_risk == 2 and not fallen and not pose["lying"]:

                    level = 3
                    status = "DANGER: HAND NEAR STOVE"
                    color = RED

                statuses.append(
                    (level, status, color)
                )

                # ==========================
                # 7. Tracking History
                # ==========================

                center = tuple(
                    np.mean(
                        pose["ground_points"],
                        axis=0
                    ).astype(int)
                )

                if track_id is not None:

                    self.history[track_id].append(
                        center
                    )

                    trail = np.array(
                        self.history[track_id],
                        dtype=np.int32
                    )

                    if len(trail) > 1:

                        cv2.polylines(
                            display,
                            [trail],
                            False,
                            BLUE,
                            2
                        )

                # ==========================
                # 8. Draw Person
                # ==========================

                x1, y1, x2, y2 = bbox.astype(int)

                cv2.rectangle(
                    display,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                person_label = (
                    str(track_id)
                    if track_id is not None
                    else f"U{i}"
                )

                cv2.putText(
                    display,
                    f"ID {person_label}: {status}",
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, color, 2
                )

                for point in pose["body_points"]:

                    cv2.circle(
                        display,
                        point,
                        5,
                        color,
                        -1
                    )

                angle = pose["angle"]

                angle_text = (
                    f"{angle:.1f}"
                    if angle is not None
                    else "UNKNOWN"
                )

                cv2.putText(
                    display,
                    f"Angle: {angle_text}",
                    (x1, min(frame.shape[0] - 8, y2 + 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1
                )

                # ==========================
                # 9. Generate Alerts
                # ==========================

                alert_id = (
                    track_id
                    if track_id is not None
                    else f"UNTRACKED_{i}"
                )

                self.alert(
                    alert_id,
                    level,
                    status,
                    now
                )

        # Remove stale tracking data

        for track_id in list(self.last_seen):

            if now - self.last_seen[track_id] > 3:

                self.previous_alerts.pop(
                    track_id, None
                )

                self.history.pop(
                    track_id, None
                )

                self.last_seen.pop(
                    track_id, None
                )

        # ==================================
        # 10. Global System Status
        # ==================================

        if statuses:

            level, status, color = max(
                statuses,
                key=lambda item: item[0]
            )

        elif not self.stoves:

            status = "STOVE NOT FOUND - UNKNOWN"
            color = GRAY

        else:

            status = "NO PERSON VISIBLE"
            color = GRAY

        elapsed = time.perf_counter() - start

        instant_fps = 1 / max(elapsed, 1e-6)

        self.fps = (
            instant_fps
            if self.fps == 0
            else 0.9 * self.fps + 0.1 * instant_fps
        )

        cv2.rectangle(
            display,
            (0, 0),
            (display.shape[1], 75),
            (20, 20, 20),
            -1
        )

        cv2.putText(
            display,
            f"STATUS: {status}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, color, 2
        )

        cv2.putText(
            display,
            f"FPS: {self.fps:.1f} | Stoves: {len(self.stoves)}",
            (10, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2
        )

        return display


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--source", default="0")

    parser.add_argument(
        "--stove-conf", type=float, default=0.25
    )

    parser.add_argument(
        "--person-conf", type=float, default=0.35
    )

    parser.add_argument(
        "--imgsz", type=int, default=640
    )

    parser.add_argument(
        "--danger-depth", type=float, default=0.65
    )

    parser.add_argument(
        "--warning-depth", type=float, default=1.20
    )

    parser.add_argument(
        "--margin", type=float, default=0.25
    )

    parser.add_argument(
        "--no-show", action="store_true",
        help="Process the source without opening an OpenCV display window."
    )

    args = parser.parse_args()

    if not (
        0 < args.danger_depth < args.warning_depth
        and args.margin >= 0
    ):
        parser.error("Invalid danger zone dimensions")

    monitor = SafetyMonitor(args)

    source = (
        int(args.source)
        if args.source.isdigit()
        else args.source
    )

    # ======================================
    # STATIC IMAGE MODE
    # ======================================

    image_extensions = [
        ".jpg", ".jpeg", ".png",
        ".bmp", ".webp"
    ]

    if (
        isinstance(source, str)
        and Path(source).suffix.lower() in image_extensions
    ):

        frame = cv2.imread(source)

        if frame is None:
            raise FileNotFoundError(source)

        display = monitor.process(
            frame,
            time.monotonic(),
            static=True
        )

        output_dir = ROOT / "Results"

        output_dir.mkdir(exist_ok=True)

        output = (
            output_dir
            / f"integrated_{Path(source).stem}.jpg"
        )

        cv2.imwrite(str(output), display)

        print(f"[SAVED] {output}")

        if not args.no_show:
            cv2.imshow(
                "Integrated Image Test",
                display
            )

            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return

    # ======================================
    # CAMERA / VIDEO MODE
    # ======================================

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():

        raise RuntimeError(
            f"Cannot open source: {source}"
        )

    video_fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(video_fps) or video_fps <= 0:
        video_fps = 30.0

    frame_number = 0

    print("[INFO] Monitoring started")
    print("[INFO] R = Rescan stove")
    print("[INFO] Q = Quit")

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            now = (
                time.monotonic()
                if isinstance(source, int)
                else frame_number / video_fps
            )

            display = monitor.process(
                frame,
                now
            )

            key = -1

            if not args.no_show:
                cv2.imshow(
                    "Integrated Child Safety Monitor",
                    display
                )

                key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("r"):

                monitor.stoves = []

                monitor.last_scan = -float("inf")

                print("[INFO] Rescanning stove...")

    finally:

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
