import cv2
import os
import time
import numpy as np
import face_recognition


def iou(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    xa = max(x1, x2)
    ya = max(y1, y2)
    xb = min(x1 + w1, x2 + w2)
    yb = min(y1 + h1, y2 + h2)

    inter_w = max(0, xb - xa)
    inter_h = max(0, yb - ya)
    inter_area = inter_w * inter_h
    union = (w1 * h1) + (w2 * h2) - inter_area
    return 0.0 if union <= 0 else inter_area / union


def merge_candidates(candidates, iou_threshold=0.35):
    if not candidates:
        return []

    ordered = sorted(candidates, key=lambda item: item[2] * item[3], reverse=True)
    kept = []

    for x, y, w, h, hint in ordered:
        overlap = False
        for kx, ky, kw, kh, _ in kept:
            if iou((x, y, w, h), (kx, ky, kw, kh)) > iou_threshold:
                overlap = True
                break
        if not overlap:
            kept.append((x, y, w, h, hint))

    return kept


def load_dnn_detector():
    proto_candidates = [
        "deploy.prototxt",
        os.path.join("models", "deploy.prototxt"),
    ]
    model_candidates = [
        "res10_300x300_ssd_iter_140000.caffemodel",
        os.path.join("models", "res10_300x300_ssd_iter_140000.caffemodel"),
    ]

    proto = next((p for p in proto_candidates if os.path.exists(p)), None)
    model = next((m for m in model_candidates if os.path.exists(m)), None)
    if not proto or not model:
        return None

    try:
        return cv2.dnn.readNetFromCaffe(proto, model)
    except Exception:
        return None


def detect_dnn(frame, net, confidence_threshold=0.45, min_size=16):
    if net is None:
        return []

    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    results = []
    for i in range(detections.shape[2]):
        conf = float(detections[0, 0, i, 2])
        if conf < confidence_threshold:
            continue
        x1, y1, x2, y2 = (detections[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))
        bw = x2 - x1
        bh = y2 - y1
        if bw > min_size and bh > min_size:
            results.append((x1, y1, bw, bh, "front"))

    return results


def detect_hog_and_haar(frame, frontal_default, frontal_alt2, profile_cascade):
    scale = 0.5
    small = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
    rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    candidates = []

    boxes = face_recognition.face_locations(rgb_small, number_of_times_to_upsample=1, model="hog")
    if not boxes:
        boxes = face_recognition.face_locations(rgb_small, number_of_times_to_upsample=2, model="hog")

    for top, right, bottom, left in boxes:
        x = int(left / scale)
        y = int(top / scale)
        w = int((right - left) / scale)
        h = int((bottom - top) / scale)
        candidates.append((x, y, w, h, "front"))

    for detector in (frontal_default, frontal_alt2):
        detected = detector.detectMultiScale(
            gray_small,
            scaleFactor=1.08,
            minNeighbors=3,
            minSize=(24, 24),
        )
        for x, y, w, h in detected:
            candidates.append((int(x / scale), int(y / scale), int(w / scale), int(h / scale), "front"))

    profile_right = profile_cascade.detectMultiScale(
        gray_small,
        scaleFactor=1.08,
        minNeighbors=3,
        minSize=(24, 24),
    )
    for x, y, w, h in profile_right:
        candidates.append((int(x / scale), int(y / scale), int(w / scale), int(h / scale), "right"))

    flipped = cv2.flip(gray_small, 1)
    profile_left_flipped = profile_cascade.detectMultiScale(
        flipped,
        scaleFactor=1.08,
        minNeighbors=3,
        minSize=(24, 24),
    )
    for x, y, w, h in profile_left_flipped:
        mapped_x = gray_small.shape[1] - x - w
        candidates.append((int(mapped_x / scale), int(y / scale), int(w / scale), int(h / scale), "left"))

    return candidates


name = input("Enter student name: ")
path = f"dataset/{name}"
os.makedirs(path, exist_ok=True)

cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cam.set(cv2.CAP_PROP_FPS, 60)
cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

frontal_default = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
frontal_alt2 = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
dnn_net = load_dnn_detector()

phase_order = ["front", "left", "right", "up", "down"]
phase_target = 20
target_total = len(phase_order) * phase_target
captured_by_angle = {phase: 0 for phase in phase_order}

count = 0
current_phase_index = 0
capture_interval = 0.20
last_capture_time = 0.0
phase_start_time = time.time()

fps_estimate = 0.0
last_frame_time = time.time()
frame_index = 0
detect_every = 5
last_detections = []

detector_mode = "DNN" if dnn_net is not None else "HOG+HAAR"
print(f"Auto capture started ({detector_mode}). Follow on-screen turn. Press ESC to stop.")

jpeg_params = [cv2.IMWRITE_JPEG_QUALITY, 95]

while True:
    ret, frame = cam.read()
    if not ret:
        break

    frame_index += 1

    now_frame = time.time()
    dt = max(now_frame - last_frame_time, 1e-6)
    inst_fps = 1.0 / dt
    fps_estimate = inst_fps if fps_estimate == 0.0 else (fps_estimate * 0.9 + inst_fps * 0.1)
    last_frame_time = now_frame

    display = frame.copy()

    if frame_index % detect_every == 0:
        candidates = []
        if dnn_net is not None:
            small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            dnn_faces = detect_dnn(small_frame, dnn_net)
            candidates.extend([(x * 2, y * 2, w * 2, h * 2, hint) for (x, y, w, h, hint) in dnn_faces])
        else:
            candidates.extend(detect_hog_and_haar(frame, frontal_default, frontal_alt2, profile_cascade))

        last_detections = merge_candidates(candidates, iou_threshold=0.30)

    faces = last_detections
    detected_angle = "none"

    if faces:
        areas = [w * h for (_, _, w, h, _) in faces]
        best_idx = int(np.argmax(areas))
        x, y, w, h, hint = faces[best_idx]

        detected_angle = hint
        current_phase = phase_order[current_phase_index] if current_phase_index < len(phase_order) else "done"

        x = max(0, x)
        y = max(0, y)
        w = max(1, w)
        h = max(1, h)

        face_area = w * h
        frame_area = frame.shape[0] * frame.shape[1]
        area_ratio = face_area / max(1, frame_area)

        roi = frame[y : y + h, x : x + w]
        blur_score = 0.0
        if roi.size > 0:
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            blur_score = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())

        quality_ok = area_ratio > 0.012 and blur_score > 18.0

        cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            display,
            f"Detected: {detected_angle} | Quality: {'OK' if quality_ok else 'LOW'}",
            (x, max(25, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
        )

        now = time.time()
        if (now - last_capture_time) >= capture_interval and quality_ok:
            phase_elapsed = now - phase_start_time
            allow_capture = True
            if current_phase == "left" and detected_angle not in ("left", "front") and phase_elapsed < 6.0:
                allow_capture = False
            if current_phase == "right" and detected_angle not in ("right", "front") and phase_elapsed < 6.0:
                allow_capture = False

            if allow_capture:
                angle_tag = current_phase
                filename = f"{count:03d}_{angle_tag}.jpg"
                cv2.imwrite(f"{path}/{filename}", frame, jpeg_params)
                captured_by_angle[angle_tag] += 1
                count += 1
                last_capture_time = now
                print(f"Captured {count}/{target_total}: {filename}")

                if captured_by_angle[current_phase] >= phase_target and current_phase_index < len(phase_order) - 1:
                    current_phase_index += 1
                    phase_start_time = time.time()

    current_phase = phase_order[current_phase_index] if current_phase_index < len(phase_order) else "done"

    cv2.putText(
        display,
        f"Captured: {count}/{target_total} | Turn: {current_phase} | Detected: {detected_angle}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 255, 0),
        2,
    )

    cv2.putText(
        display,
        f"F:{captured_by_angle['front']} L:{captured_by_angle['left']} R:{captured_by_angle['right']} U:{captured_by_angle['up']} D:{captured_by_angle['down']}",
        (10, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (0, 255, 0),
        2,
    )

    cv2.putText(
        display,
        f"Preview FPS: {fps_estimate:.1f} | Mode: {detector_mode}",
        (10, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (0, 255, 0),
        2,
    )

    cv2.imshow("Capture Faces", display)

    if count >= target_total:
        print("Automatic capture complete")
        break

    if cv2.waitKey(1) == 27:
        break

cam.release()
cv2.destroyAllWindows()
