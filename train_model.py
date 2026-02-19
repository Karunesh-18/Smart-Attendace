import face_recognition
import os
import pickle

dataset_path = "dataset"
valid_ext = {".jpg", ".jpeg", ".png", ".bmp"}

encodings = []
names = []

for student in os.listdir(dataset_path):
    student_path = f"{dataset_path}/{student}"
    if not os.path.isdir(student_path):
        continue

    for img_name in os.listdir(student_path):
        _, ext = os.path.splitext(img_name.lower())
        if ext not in valid_ext:
            continue

        path = f"{dataset_path}/{student}/{img_name}"
        image = face_recognition.load_image_file(path)
        boxes = face_recognition.face_locations(
            image, number_of_times_to_upsample=1, model="hog"
        )

        if not boxes:
            continue

        enc = face_recognition.face_encodings(
            image, known_face_locations=boxes, num_jitters=3, model="large"
        )

        if enc:
            encodings.append(enc[0])
            names.append(student)

        flipped = image[:, ::-1, :]
        boxes_flipped = face_recognition.face_locations(
            flipped, number_of_times_to_upsample=1, model="hog"
        )
        enc_flipped = face_recognition.face_encodings(
            flipped, known_face_locations=boxes_flipped, num_jitters=3, model="large"
        )
        if enc_flipped:
            encodings.append(enc_flipped[0])
            names.append(student)

data = {"encodings": encodings, "names": names}

with open("encodings.pkl", "wb") as f:
    pickle.dump(data, f)

print("Training Completed")
print("Total encodings:", len(encodings))
