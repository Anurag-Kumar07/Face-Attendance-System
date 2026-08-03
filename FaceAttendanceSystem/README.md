# AI Face Recognition Attendance Management System

A production-quality final-year Python project for registering students with a webcam, recognizing faces in real time, marking attendance automatically, and generating monthly Excel reports.

## Features

- Student registration with Student ID, name, age, and course.
- Webcam-based capture of approximately 50 face images per student.
- Face embedding training after registration.
- Real-time face recognition with student name, ID, and confidence.
- One attendance record per student per day.
- Dashboard showing total students, today's attendance, present, absent, and attendance percentage.
- Monthly Excel report generation.
- SQLite database storage.
- Error handling for duplicate IDs, unavailable camera, invalid input, missing faces, database issues, and corrupted image files.

## Folder Structure

```text
FaceAttendanceSystem/
    .venv/
    dataset/
    database/
        attendance.db
    models/
    reports/
    logs/
    assets/
    src/
        __init__.py
        main.py
        config.py
        database.py
        registration.py
        attendance.py
        recognition.py
        trainer.py
        report_generator.py
        dashboard.py
        camera.py
        utils.py
    requirements.txt
    README.md
```

## Installation

Open a terminal in the `FaceAttendanceSystem` folder.

### 1. Create a virtual environment

```bash
python -m venv .venv
```

### 2. Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

The default installation is Windows-friendly and uses OpenCV for face detection
and recognition templates.

### Optional: install the advanced face_recognition backend

The project can also use the `face_recognition` package automatically when it is
installed. This package depends on `dlib`, which may fail to build on Windows if
CMake and Microsoft Visual C++ Build Tools are missing.

```bash
pip install -r requirements-face-recognition.txt
```

If `dlib` fails, skip this optional step. The application will still run with the
default OpenCV backend.

## Fix for `No module named cv2`

This usually happens when `pip install -r requirements.txt` stopped early while
trying to build `dlib`. Run these commands inside the activated `.venv`:

```powershell
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
python src/main.py
```

## How to Run

From the `FaceAttendanceSystem` folder:

```bash
python src/main.py
```

The SQLite database is created automatically at:

```text
database/attendance.db
```

## How to Use

1. Click **Register Student**.
2. Enter Student ID, name, age, and course.
3. The webcam opens and captures face images. Move the face slightly left, right, up, and down for better training data.
4. The system trains the face embedding automatically.
5. Click **Mark Attendance**.
6. When a registered student is recognized, attendance is marked as `Present`.
7. Click **Generate Report** to create a monthly Excel report in the `reports/` folder.

Camera windows can be closed by pressing `Q`.

## Database Design

### Students

- `student_id`
- `name`
- `age`
- `course`

### FaceEmbeddings

- `student_id`
- `embedding`

### Attendance

- `attendance_id`
- `student_id`
- `date`
- `time`
- `status`

## Screenshots Placeholder

Add screenshots here after running the project:

- Dashboard
- Student Registration
- Face Recognition Window
- Excel Report

## Future Improvements

- Add admin login and role-based access.
- Add CSV/PDF report export.
- Add attendance filtering by course.
- Add student photo preview in the dashboard.
- Add support for multiple cameras.
- Add cloud backup for attendance data.
- Add model retraining from the dashboard.
