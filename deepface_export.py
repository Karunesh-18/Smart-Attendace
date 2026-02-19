import os
import pickle
import numpy as np
from deepface import DeepFace

DB_PATH = "dataset"
MODEL_NAME = "ArcFace"
DETECTOR_BACKEND = "opencv"
FALLBACK_BACKEND = "retinaface"
OUTPUT_FILE = "deepface_embeddings.pkl"
DISTANCE_METRIC = "cosine"
THRESHOLD = 0.40


def iter_images(root):
    for person in os.listdir(root):
        person_path = os.path.join(root, person)
        if not os.path.isdir(person_path):
            continue
        for img_name in os.listdir(person_path):
            if os.path.splitext(img_name.lower())[1] not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            yield person, os.path.join(person_path, img_name)


def normalize(vec):
    arr = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(arr)
    return arr if norm == 0 else (arr / norm)


def main():
    embeddings = []
    names = []
    processed = 0
    saved = 0

    for person, img_path in iter_images(DB_PATH):
        processed += 1
        reps = []

        try:
            reps = DeepFace.represent(
                img_path=img_path,
                model_name=MODEL_NAME,
                detector_backend=DETECTOR_BACKEND,
                enforce_detection=False,
                align=True,
            )
        except Exception:
            reps = []

        if not reps and FALLBACK_BACKEND:
            try:
                reps = DeepFace.represent(
                    img_path=img_path,
                    model_name=MODEL_NAME,
                    detector_backend=FALLBACK_BACKEND,
                    enforce_detection=False,
                    align=True,
                )
            except Exception:
                reps = []

        if not reps:
            continue

        embedding = reps[0].get("embedding")
        if embedding is None:
            continue

        embeddings.append(normalize(embedding))
        names.append(person)
        saved += 1

        if saved % 20 == 0:
            print(f"Processed: {processed} | Saved: {saved}")

    data = {
        "embeddings": embeddings,
        "names": names,
        "model_name": MODEL_NAME,
        "detector_backend": f"{DETECTOR_BACKEND}|{FALLBACK_BACKEND}",
        "distance_metric": DISTANCE_METRIC,
        "threshold": THRESHOLD,
    }

    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(data, f)

    print(f"Saved {len(names)} embeddings to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
