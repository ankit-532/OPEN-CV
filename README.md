# Face Verification System

## Overview

The Face Verification System is a Python-based application that uses computer vision and facial recognition to register users and verify their identity in real time through a webcam.

The system captures facial features, stores their encodings in a local database, and compares live camera input with the stored data to recognize registered users.

## Features

* Register new faces using a webcam.
* Store face encodings in a local database (`face_database.pkl`).
* Real-time face verification.
* Display recognized person's name with a confidence score.
* Detect and label unknown faces.
* Simple menu-driven interface.

## Technologies Used

* Python
* OpenCV
* face_recognition
* NumPy
* Pickle

## Requirements

Install the required libraries:

```bash
pip install opencv-python face_recognition numpy
```

## How to Run

1. Run the program:

```bash
python faced.py
```

2. Select an option:

* **1** – Register a new face
* **2** – Start live verification
* **3** – Exit

## Project Workflow

1. Register a user's face.
2. Capture facial encoding.
3. Save encoding to `face_database.pkl`.
4. Start live verification.
5. Compare the live face with stored encodings.
6. Display the recognized name and confidence score.

## Project Structure

```
Face Verification System
│
├── faced.py
├── face_database.pkl
└── README.md
```

## Future Improvements

* Multiple face registration from different angles.
* User authentication with login history.
* Face mask detection.
* GUI using Tkinter or PyQt.
* Database integration (MySQL/MongoDB).
* Cloud-based face storage.

## Author

**Ankit Singh**
B.Tech (Artificial Intelligence & Machine Learning)
