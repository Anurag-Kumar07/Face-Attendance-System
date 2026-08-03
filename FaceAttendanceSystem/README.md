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

## Tech Stack
- Python
- OpenCV
- face_recognition
- Tkinter
- SQLite
- Pandas
- NumPy
- OpenPyXL
- Git & GitHub

## Future Improvements
- Multi-camera support
- Cloud database
- Email attendance reports
- Face mask detection