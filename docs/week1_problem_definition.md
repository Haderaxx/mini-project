# Week 1: Problem Definition

## 1. Problem Statement
In traditional educational institutions and corporate offices, tracking student or employee attendance is critical for maintaining academic standards and operational discipline. However, conventional methods of recording attendance are highly inefficient, error-prone, and open to manipulation. 

This project aims to design and develop an automated, contact-free **Face Recognition Attendance System** that leverages computer vision and machine learning. By utilizing a system webcam to detect and recognize registered faces in real-time, the system automatically logs attendance into a secure PostgreSQL database, eliminating human intervention and enhancing data integrity.

---

## 2. Limitations of Manual and Legacy Attendance Systems
Traditional methods, such as paper registers, card-based swiping, or fingerprint scanners, present several operational challenges:

| Attendance Method | Key Limitations |
| :--- | :--- |
| **Paper-Based Registers** | - **Proxy Attendance:** Students can easily mark attendance for absent peers.<br>- **Time Inefficiency:** Taking attendance manually for 60+ students consumes 10-15 minutes of lecture time.<br>- **Data Loss & Damage:** Physical registers are prone to tearing, spilling, or misplacement.<br>- **No Real-Time Insights:** Generating weekly or monthly reports requires manual calculation and entry, slowing down administration. |
| **RFID / Barcode Cards** | - **Card Sharing:** One student can carry multiple RFID cards to mark proxies.<br>- **Card Loss:** Frequent replacement costs and administrative workload to reissue lost cards. |
| **Fingerprint Scanners** | - **Hygiene Concerns:** Sharing a contact-based sensor among hundreds of individuals increases the risk of spreading disease.<br>- **Throughput Bottleneck:** Placing fingers on a scanner forms queues, causing delays during peak arrival times.<br>- **Sensor Issues:** Dirt, sweat, or skin abrasions lead to high False Rejection Rates (FRR). |

---

## 3. Project Objectives
The core objectives of the proposed system are:
1. **Automation:** To fully automate the process of recording attendance, from face capture to database updates, requiring zero manual logs.
2. **Proxy Prevention:** To secure the attendance process by requiring physical presence and facial verification.
3. **High Accuracy:** To achieve high recognition accuracy and low latency under varying ambient lighting conditions.
4. **Data Analytics:** To store logs securely in a relational database, facilitating real-time queries and report generation.
5. **Seamless Registration:** To offer a simple registration process where student details and facial datasets are captured and stored efficiently.

---

## 4. Project Scope
The scope of this mini-project includes:
- **Target Environment:** Designed for classrooms or medium-sized office rooms with standard ambient lighting.
- **Hardware setup:** Runs on standard computer hardware using a local webcam (integrated or USB).
- **Face Capture & Preprocessing:** Handles image capture from webcam, face detection via Haar Cascades, and preprocessing (cropping, resizing to 150x150, contrast enhancement).
- **Backend Storage:** Utilizes a local PostgreSQL database to store admin credentials, student enrollment data, and daily attendance logs.
- **Administration:** A web-based interface (proposed for later weeks) for admins to manage student records, register new students, and export attendance spreadsheets.
