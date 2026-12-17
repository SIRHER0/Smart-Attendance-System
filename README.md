Smart Attendance System Using Face Recognition

A web-based attendance management system that uses face recognition to help instructors record student attendance during class sessions.

The system is designed to reduce the time and effort required for traditional attendance procedures. Administrators manage students, instructors, courses, and enrollments, while instructors create attendance sessions and use a browser camera to recognize enrolled students.

⸻

1. Project Overview

The Smart Attendance System provides two main user roles:

* Admin: Manages students, instructors, courses, face enrollment, and course assignments.
* Doctor: Views assigned courses, creates attendance sessions, records attendance using face recognition, and reviews session results.

The system uses:

* Python and Flask for the backend.
* OpenCV for image processing.
* YuNet for face detection.
* SFace for face feature extraction and recognition.
* SQLite for data storage.
* HTML, CSS, and JavaScript for the web interface.

The system follows a session-based attendance model. Attendance is recorded separately for each student in each session.

2. Main Features

Administrator

* Secure administrator login.
* Add, edit, activate, and deactivate student accounts.
* Register student face embeddings.
* Cancel an ongoing face enrollment operation.
* Add and manage instructor accounts.
* Add and manage courses.
* Assign courses to instructors and withdraw assignments.
* Enroll students in courses and withdraw enrollments.
* View dashboard statistics.

Doctor

* Secure instructor login.
* View assigned courses.
* Create attendance sessions.
* Start browser-camera attendance processing.
* View the session student roster.
* Monitor attendance results.
* Close attendance sessions.

Face Recognition

* Detect multiple faces in an attendance frame.
* Extract face features using SFace.
* Compare detected faces with registered students in the current session.
* Prevent duplicate attendance records within the same session.

3. Technologies

Technology	Purpose
Python	Main programming language
Flask	Web application framework
SQLite	Database
OpenCV	Image processing and face recognition
YuNet	Face detection
SFace	Face feature extraction
NumPy	Numerical operations
Flask-WTF	CSRF protection
HTML, CSS, JavaScript	Frontend interface

4. Requirements

* macOS or another operating system capable of running the required Python packages.
* Python 3.11 (the development environment used for this project).
* pip.
* A modern browser with camera access.
* Internet connection for downloading the face recognition models.

The pinned application dependencies are listed in requirements.txt.

5. Installation on macOS

Step 1: Create a virtual environment

Open Terminal and navigate to the project directory:

cd /path/to/Smart_Attendance_Clean_Base

Create the virtual environment:

python3 -m venv .venv

Activate it:

source .venv/bin/activate

Step 2: Install dependencies

Upgrade pip:

python -m pip install --upgrade pip

Install the project requirements:

python -m pip install -r requirements.txt

Step 3: Download face recognition models

The model files are not included in Git.

Run:

python download_models.py

The script downloads the required ONNX models into the models/ directory.

Expected files:

models/
├── face_detection_yunet_2023mar.onnx
└── face_recognition_sface_2021dec.onnx

The application expects these filenames and paths.

If the download fails, check the internet connection and verify that both model files exist before using face recognition.

6. Database Initialization

The application uses SQLite with database schema version 2.

The default database path is:

attendance.db

It is located in the project directory alongside database.py.

When the Flask application is created, create_app() calls the database initialization function.

The initialization process creates the V2 schema for a new database or validates an existing V2 database.

It does not automatically create an administrator account or migrate an older database schema.

7. Create the First Administrator

There are no default administrator credentials.

After the database has been initialized, create the first administrator using:

python create_admin.py --db-path attendance.db

The script asks for:

* Username.
* Full name.
* Password.
* Password confirmation.

The password must contain at least 12 characters.

The script hashes the password before storing it in the database. It does not store the plain-text password.

Only the first administrator can be created through this bootstrap operation. The database function rejects an attempt to create another administrator.

Important: Provide the path to the intended database explicitly. Do not run the command against an existing database unless you intend to create the administrator in that database.

8. Configuration

The application supports the following environment variables:

Variable	Purpose	Default
SECRET_KEY	Flask session and security key	Randomly generated at startup
COOKIE_SECURE	Enables secure session cookies for HTTPS	false

For local development over HTTP:

export COOKIE_SECURE=false

Set a stable secret key before starting the application:

export SECRET_KEY='replace-with-a-long-random-secret'

Use your own secret value and keep it private.

The secret key should remain stable between application restarts. If it changes, existing sessions may become invalid.

When deploying over HTTPS, enable secure cookies:

export COOKIE_SECURE=true

Do not enable this setting when testing over ordinary local HTTP.

9. Run the Application

Activate the virtual environment:

source .venv/bin/activate

Start the Flask application:

flask --app application:create_app run --host 127.0.0.1 --port 5000

Open the application in your browser:

http://127.0.0.1:5000

The first application startup initializes the database schema if necessary.

If the database is new, stop the server after initialization, create the first administrator using the previous section, and restart the application.

The application factory is create_app() in application.py.

The older app.py file belongs to the legacy implementation and is not the official entry point for the current application.

10. System Workflow

Administrator Workflow

1. Log in using the administrator account.
2. Add student records.
3. Register a face embedding for each active student.
4. Add instructor accounts.
5. Add courses.
6. Assign courses to instructors.
7. Enroll students in their respective courses.
8. Manage records and review dashboard statistics.

Instructor Workflow

1. Log in using the instructor account.
2. View assigned courses.
3. Select a course.
4. Create a new attendance session.
5. Allow browser camera access.
6. Start attendance processing.
7. Monitor recognized students and attendance results.
8. Close the session when attendance is complete.

Session-Based Attendance

When a session is created, the system captures a historical snapshot of the students enrolled in that course.

Face recognition during that session is restricted to the students in this snapshot.

This preserves the session roster even if course enrollments change later.

A student can have only one attendance record per session. Repeated recognition of the same student does not create duplicate attendance records.

11. Face Recognition Pipeline

The system uses two OpenCV Zoo models:

YuNet — Face Detection

YuNet detects faces in image frames.

The current detector configuration uses:

score_threshold = 0.9

The attendance service processes all detected faces in a frame.

SFace — Face Feature Extraction

SFace extracts a numerical representation of a detected face.

The resulting feature vector has the shape:

(1, 128)

The system stores the registered face embedding in the face_embeddings database table.

Face Enrollment

The current enrollment service:

1. Receives frames from the browser.
2. Detects faces.
3. Selects the largest detected face.
4. Extracts face embeddings.
5. Collects 15 samples.
6. Enforces a minimum interval of 0.3 seconds between accepted samples.
7. Calculates the average embedding.
8. Stores the resulting embedding in the database.

The original face images are not stored as enrollment records.

Attendance Recognition

During an attendance session:

1. The browser captures a video frame.
2. The frame is sent to the Flask backend.
3. YuNet detects faces.
4. SFace extracts embeddings for detected faces.
5. Each detected face is compared with the registered embeddings of students in the current session.
6. Cosine similarity is used to evaluate the match.
7. A match is accepted when its score is greater than or equal to the configured threshold.

The current matching threshold is:

COSINE_MATCH_THRESHOLD = 0.363

This is the current implementation value. It has not yet been calibrated through a real classroom accuracy evaluation.

12. Camera Processing

The application uses the browser camera rather than directly opening a server-side webcam.

The frontend requests camera permission through:

navigator.mediaDevices.getUserMedia()

The browser captures frames, converts them to JPEG, and sends them to Flask using FormData.

Protected POST requests use CSRF protection. Frame-processing and cancellation requests also send the relevant enrollment or session context token where required.

The backend decodes the received image into an OpenCV-compatible array and processes it in memory.

The application does not implement a permanent image-storage workflow for attendance or enrollment frames.

Camera Access Requirements

* The user must grant camera permission in the browser.
* The camera must be available to the browser.
* Browser camera access generally requires HTTPS or a trusted local context such as localhost.
* Remote deployment must use HTTPS for browser camera access.

13. Privacy and Stored Data

The application is designed not to retain student photographs as permanent attendance or enrollment records.

Images are used temporarily for face detection and feature extraction.

The persistent face-related data consists of:

* Face embeddings.
* Attendance records.
* Recognition match scores.

The application does not explicitly save camera frames as image files or insert them into the database.

The browser-to-server image transfer may involve temporary request buffering by the web framework. This is not the same as permanent application storage.

The system should therefore be described as not permanently storing student camera images, rather than claiming that image data never exists in temporary memory or request buffers.

14. Database Structure

The current database schema is version 2.

Table	Description
users	Administrator and instructor accounts
students	Student information and account status
face_embeddings	Registered face embeddings and model versions
courses	Course information
doctor_courses	Instructor-course assignments
enrollments	Student-course enrollments
sessions	Attendance sessions
session_enrollments	Historical student roster snapshots for sessions
attendance	Attendance records and match scores

Important Database Notes

* A student can be enrolled in multiple courses.
* An instructor can be assigned multiple courses.
* A course can have multiple attendance sessions.
* Each session maintains its own roster snapshot.
* Attendance is unique per student per session.
* Face embeddings are stored separately from student profile records.
* The database initialization function does not automatically migrate older database schemas.

15. Tests

The project contains automated tests for important application components, including:

* Route-level access control and authorization behavior.
* Administrator and instructor route workflows.
* Session context management.
* Enrollment context management.
* Face enrollment service.
* Face recognition service.
* Camera-related routes.

The current test suite includes mocked camera and recognition operations. It does not provide a real-camera integration test or a complete evaluation of authentication security.

pytest is not currently included in requirements.txt.

Install it separately in the development environment:

python -m pip install pytest

Run the complete test suite:

python -m pytest -v

Passing automated tests does not establish real-world recognition accuracy or confirm that a physical camera works correctly.

16. Current Limitations and Future Testing

The following items require additional testing or development:

* Real classroom camera testing.
* Recognition accuracy evaluation under different lighting and seating conditions.
* False acceptance and false rejection evaluation.
* Camera compatibility across browsers and devices.
* Performance evaluation with multiple visible faces.
* Threshold calibration using representative classroom data.
* Face liveness detection and presentation-attack resistance.
* Deployment and testing over HTTPS.
* Additional reporting and data export functionality.

The current implementation provides session rosters and attendance summaries. A separate report-export feature such as CSV export is not currently documented as an available application feature.

Enrollment and attendance contexts are maintained in application memory. They are not distributed or persisted across application process restarts.

17. Project Structure

The main application structure includes:

Smart_Attendance_Clean_Base/
│
├── application.py
├── config.py
├── database.py
├── create_admin.py
├── download_models.py
├── face_engine.py
├── requirements.txt
│
├── routes/
│   ├── auth.py
│   ├── dashboard.py
│   ├── admin.py
│   └── doctor.py
│
├── services/
│   ├── auth_service.py
│   ├── authorization.py
│   ├── enrollment_context_manager.py
│   ├── enrollment_service.py
│   ├── face_recognition_service.py
│   └── session_context_manager.py
│
├── templates/
│
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
│
├── tests/
│
└── attendance.db

The database, virtual environment, and ONNX model files are local runtime assets and are not intended to be committed to the source repository.

18. Project Status

The current implementation includes the main application structure, database schema, authentication, administrator management, instructor workflows, session-based attendance, and face enrollment and recognition services.

The automated test suite currently passes, covering important application logic and route behavior.

However, real-camera testing, classroom accuracy evaluation, and deployment validation remain necessary before the system can be considered fully validated in a real academic environment.