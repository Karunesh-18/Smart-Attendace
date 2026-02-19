import cv2
import face_recognition
import numpy as np

cam = cv2.VideoCapture(0)

frame_count = 0
while True:
    ret, frame = cam.read()
    if not ret:
        break
    
    frame_count += 1
    
    # Resize frame for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    
    # Debug: check image properties
    if frame_count == 1:
        print(f"Frame shape: {rgb.shape}, dtype: {rgb.dtype}, min: {rgb.min()}, max: {rgb.max()}")
    
    # Ensure proper uint8 format and C-contiguous
    if rgb.dtype != np.uint8:
        rgb = (rgb * 255).astype(np.uint8) if rgb.max() <= 1.0 else rgb.astype(np.uint8)
    rgb = np.ascontiguousarray(rgb)

    faces = face_recognition.face_locations(rgb, model="hog")

    for (top, right, bottom, left) in faces:
        # Scale back up face locations since we detected on small frame
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

    cv2.imshow("Face Detection", frame)

    if cv2.waitKey(1) == 27:
        break

cam.release()
cv2.destroyAllWindows()
