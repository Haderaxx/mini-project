# Week 3: Software Requirement Specification (SRS) & System Design

This document details the software and hardware requirements, system architecture, functional/non-functional requirements, database design, and modular workflows for the proposed Face Recognition Attendance System.

---

## 1. Software Requirement Specification (SRS)

### 1.1 Product Perspective
The system is a standalone desktop application with a web-based administrative dashboard (conceptualized for Flask) linked to a relational database (PostgreSQL). It interfaces directly with a camera (webcam) to scan faces, preprocess images, generate 128D encodings, and match them with registered records in real-time.

### 1.2 User Classes and Characteristics
- **System Administrator:** Faculty or office administrator who has credentials to log in, register new students, trigger dataset collection, clear/export attendance logs, and monitor system health.
- **Students / Users:** Passively interact with the system by looking into the webcam to have their attendance registered.

---

## 2. Hardware and Software Requirements

### 2.1 Hardware Requirements
- **Processor:** Intel Core i3 or AMD Ryzen 3 (Quad-core, 2.0 GHz minimum). Intel Core i5/Ryzen 5 is recommended for low-latency video feeds.
- **System Memory (RAM):** 8 GB RAM minimum (to hold Dlib ResNet models and OpenCV frames in cache).
- **Storage:** 20 GB of free space on SSD (for fast read/write of raw and preprocessed images).
- **Camera:** Standard USB HD Webcam or integrated laptop camera (720p / 30fps minimum).
- **Network:** Local host environment; internet connection only needed during dependency installation.

### 2.2 Software Requirements
- **Operating System:** Windows 10/11 (64-bit), macOS Monterey or higher, or Ubuntu 20.04+.
- **Programming Language:** Python 3.8 – 3.11.
- **Libraries & Frameworks:**
  - **OpenCV (`opencv-python`):** For camera streaming, frame capture, and Haar Cascade face detection.
  - **NumPy:** For vector operations on pixel matrices.
  - **Dlib & face_recognition:** For extracting 128-dimensional facial embedding vectors.
  - **Psycopg2:** PostgreSQL database adapter for Python.
  - **Flask:** Light-weight web framework for administrative interfaces (conceptualized).
- **Database Management System:** PostgreSQL 14 or higher.

---

## 3. Functional and Non-Functional Requirements

### 3.1 Functional Requirements (FRs)
- **FR-1: Admin Authentication:** The system must verify administrator credentials before displaying student records, initiating dataset collection, or editing attendance data.
- **FR-2: Student Enrollment:** The system must collect student meta-data (ID, Name, Roll Number, Department) and create folder structures for their raw and processed facial images.
- **FR-3: Automated Dataset Capture:** The system must open the camera, capture exactly 30 images containing a face, crop the face, and save it.
- **FR-4: Batch Preprocessing:** The system must process raw images by converting them to appropriate sizes, aligning faces, and correcting exposure levels (histogram equalization).
- **FR-5: Live Recognition & Attendance Marking:** The system must match a live video frame against registered student embeddings. If a match is found (Euclidean Distance <= 0.55), the system must log attendance with name, date, and time.
- **FR-6: Logs Querying:** The system must support viewing, querying, and exporting attendance sheets by date and class department.

### 3.2 Non-Functional Requirements (NFRs)
- **NFR-1: Accuracy:** The system must maintain a False Acceptance Rate (FAR) under 1% and a False Rejection Rate (FRR) under 5%.
- **NFR-2: Performance (Latency):** Recognition and attendance marking must take less than 1.0 second per student face.
- **NFR-3: Reliability:** The system must handle camera disconnections gracefully without crashing, logging error codes to an admin log.
- **NFR-4: Usability:** The registration and dataset collection workflow must be straightforward, utilizing clear console messages or UI alerts.

---

## 4. System Architecture & Workflow Diagrams

### 4.1 System Architecture Diagram
The diagram below illustrates the physical flow of data from the sensor to database storage:

```mermaid
graph TD
    A["Camera Sensor (Webcam)"] -->|Streams Frames| B["OpenCV Module (Image Capture)"]
    B -->|Raw JPEG Frames| C["Preprocessing Pipeline (Cropping, Resizing, Histogram Equalization)"]
    C -->|Normalized 150x150 Face Images| D["Dlib Embedding Engine (ResNet-34)"]
    D -->|128-Dimensional Vector| E{"Operation Mode"}
    
    E -->|1. Student Registration| F["Database Storage (PostgreSQL: Student & Embedding)"]
    E -->|2. Attendance Scan| G["Euclidean Distance Matcher"]
    
    F -.->|Retrieves Stored Vectors| G
    G -->|Distance <= 0.55| H["Log Attendance (PostgreSQL: Attendance Table)"]
    G -->|Distance > 0.55| I["Signal Unknown Face"]
```

### 4.2 System Workflow
The workflow process from initial enrollment to automatic attendance marking:

```mermaid
sequenceDiagram
    autonumber
    actor Admin
    actor Student
    participant System as System Script (OpenCV/Dlib)
    participant DB as PostgreSQL Database
    
    Note over Admin, DB: Phase A: Registration & Dataset Creation
    Admin->>System: Input Student ID & Name
    System->>System: Create directory dataset/raw/student_id/
    System->>System: Turn on Webcam Feed
    loop Capture 30 Frames
        Student->>System: Stand in front of Camera
        System->>System: Detect Face (Haar Cascades)
        System->>System: Crop and Save Face to Raw folder
    end
    System->>System: Run Preprocessing (Resize 150x150, Equalize Hist)
    System->>System: Save to dataset/processed/student_id/
    Note over Admin, DB: Phase B: Embedding Extraction (Week 5+)
    System->>System: Load Preprocessed Images & Generate 128D Embeddings
    System->>DB: Save Student Profile and Average 128D Embedding array
    
    Note over Admin, DB: Phase C: Live Attendance Marking (Week 6+)
    System->>System: Capture Live Webcam frame
    System->>System: Detect Face & Crop
    System->>System: Calculate Live 128D Embedding
    System->>DB: Query Enrolled Embeddings
    DB-->>System: Return list of students & embeddings
    System->>System: Compare Euclidean Distances
    alt Distance <= 0.55
        System->>DB: Insert Attendance Entry (log_date, log_time, status='Present')
        System-->>Student: Display "Attendance Logged: [Student Name]"
    else Distance > 0.55
        System-->>Student: Display "Unknown Face"
    end
```

---

## 5. PostgreSQL Database Schema Design

For a relational, robust storage system, the database consists of three main tables. We store the 128-dimensional embedding as a PostgreSQL floating-point array (`double precision[128]`) to avoid external plugin dependencies.

```mermaid
erDiagram
    ADMINS ||--o{ ATTENDANCE_LOGS : "manages"
    STUDENTS ||--o{ ATTENDANCE_LOGS : "registers_for"
    
    ADMINS {
        integer id PK
        varchar username UNIQUE
        varchar password_hash
        varchar email
        timestamp created_at
    }
    
    STUDENTS {
        integer id PK
        varchar student_id UNIQUE
        varchar first_name
        varchar last_name
        varchar email
        varchar department
        varchar roll_number
        double_precision_array face_embedding "double precision[128]"
        timestamp created_at
    }
    
    ATTENDANCE_LOGS {
        integer id PK
        integer student_id FK
        date log_date
        time log_time
        varchar status "Present/Absent"
        timestamp logged_at
    }
```

### SQL Schema Definition (DDL)
```sql
-- 1. Table to store administrator profiles
CREATE TABLE admins (
    id SERIAL PRIMARY KEY,
    username VARCHAR(50) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    email VARCHAR(100) UNIQUE NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. Table to store student profiles and face embeddings
CREATE TABLE students (
    id SERIAL PRIMARY KEY,
    student_id VARCHAR(20) UNIQUE NOT NULL, -- e.g., 'MCA2026042'
    first_name VARCHAR(50) NOT NULL,
    last_name VARCHAR(50) NOT NULL,
    email VARCHAR(100) UNIQUE,
    department VARCHAR(50) NOT NULL,        -- e.g., 'MCA'
    roll_number VARCHAR(15) NOT NULL,
    face_embedding DOUBLE PRECISION[128],    -- Array representing Dlib's 128D vector
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 3. Table to store daily attendance logs
CREATE TABLE attendance_logs (
    id SERIAL PRIMARY KEY,
    student_id INTEGER REFERENCES students(id) ON DELETE CASCADE,
    log_date DATE NOT NULL DEFAULT CURRENT_DATE,
    log_time TIME NOT NULL DEFAULT CURRENT_TIME,
    status VARCHAR(10) NOT NULL DEFAULT 'Present', -- 'Present', 'Absent', 'Late'
    logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    -- Prevent duplicate attendance logging on the same day for a student
    CONSTRAINT unique_attendance_per_day UNIQUE (student_id, log_date)
);

-- Indexes for performance optimization
CREATE INDEX idx_students_student_id ON students(student_id);
CREATE INDEX idx_attendance_date ON attendance_logs(log_date);
```

---

## 6. Project Modules Description

- **Module 1: Admin Login:** A secure portal for instructors/administrators to manage system configurations, register students, configure camera feeds, and audit/export reports.
- **Module 2: Student Registration:** Form interface where administrators input student details (name, roll number, class) before launching facial capture.
- **Module 3: Dataset Collection:** Active OpenCV interface that connects to the camera feed, identifies real-time faces, captures 30 separate frames, and writes them to a hierarchical raw directory.
- **Module 4: Face Recognition (Week 5+):** Background matching system that processes webcam frames in real-time, extracts 128D embeddings, searches for matches against the database using thresholded Euclidean distance, and identifies the student.
- **Module 5: Attendance Management (Week 6+):** Automates logging identified student logs into `attendance_logs` table, manages entry status, and exposes endpoints to download CSV files.
