import cv2
import face_recognition
import numpy as np
import pickle
import os

# ------------------- SETTINGS -------------------
DATA_FILE = "face_database.pkl"

# ------------------- FUNCTIONS -------------------
def load_database():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "rb") as f:
            return pickle.load(f)
    return {}

def save_database(db):
    with open(DATA_FILE, "wb") as f:
        pickle.dump(db, f)

def register_face(name):
    cap = cv2.VideoCapture(0)
    print(f"[INFO] Capturing face for {name}. Press 's' to save.")

    while True:
        ret, frame = cap.read()
        cv2.putText(frame, f"Press 's' to save face for {name}", (30, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.startWindowThread()
        cv2.imshow("Register Face", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            face_locations = face_recognition.face_locations(frame)
            if face_locations:
                encoding = face_recognition.face_encodings(frame, face_locations)[0]
                db = load_database()
                db[name] = encoding
                save_database(db)
                print(f"[INFO] Face for {name} saved successfully.")
            else:
                print("[ERROR] No face detected. Try again.")
            break
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def verify_faces_live():
    db = load_database()
    if not db:
        print("[ERROR] No faces in database. Add some first.")
        return

    known_names = list(db.keys())
    known_encodings = list(db.values())

    cap = cv2.VideoCapture(0)
    print("[INFO] Starting live verification. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(known_encodings, face_encoding)
            face_distances = face_recognition.face_distance(known_encodings, face_encoding)

            best_match_index = np.argmin(face_distances)
            confidence = (1 - face_distances[best_match_index]) * 100  # Confidence score %

            if matches[best_match_index]:
                name = f"{known_names[best_match_index]} ({confidence:.2f}%)"
                color = (0, 255, 0)
            else:
                name = f"Unknown ({confidence:.2f}%)"
                color = (0, 0, 255)

            # Scale back up face locations
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.putText(frame, "Press 'q' to quit", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.startWindowThread()
        cv2.imshow("Live Verification", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ------------------- MAIN MENU -------------------
while True:
    print("\n--- FACE VERIFICATION SYSTEM ---")
    print("1. Register a new face")
    print("2. Start live verification")
    print("3. Exit")
    choice = input("Enter choice: ")

    if choice == '1':
        name = input("Enter name: ")
        register_face(name)
    elif choice == '2':
        verify_faces_live()
    elif choice == '3':
        break
    else:
        print("[ERROR] Invalid choice. Try again.")
