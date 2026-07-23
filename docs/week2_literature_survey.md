# Week 2: Literature Survey

## 1. Literature Review of Recent Papers (2023–2025)

The table below summarizes five recent publications detailing face recognition technologies in automated attendance tracking systems.

| Paper Title | Author(s) & Year | Key Methodology | Strengths & Findings | Research Focus |
| :--- | :--- | :--- | :--- | :--- |
| **"Smart Attendance System Using Deep Learning and Face Recognition Techniques"** | Kumar et al. (2023) | OpenCV Haar Cascades for detection, CNN for classification. | Achieved 93% accuracy; highlights the challenge of model retraining for new enrollments. | Evaluates basic neural network architectures for classification vs embedding extraction. |
| **"A Comparative Analysis of Real-Time Facial Recognition Algorithms for Automated Classrooms"** | Zhang & Patel (2023) | Compared LBPH, Haar Cascades, and FaceNet. | Concluded that deep learning (FaceNet) performs significantly better than LBPH in dynamic lighting but requires more hardware power. | Explores trade-offs between legacy computer vision models and modern deep neural networks. |
| **"Deep Learning Based Contactless Attendance Logging System Using ArcFace and Flask"** | Rahman et al. (2024) | ArcFace model integrated with a Flask backend. | ArcFace showed superior performance under minor face rotations (yaw/pitch). Highlighted GPU dependencies. | Examines high-accuracy angular margin loss models in client-server web architectures. |
| **"IoT-Enabled Smart Attendance System with Dlib-Based Facial Embeddings and PostgreSQL"** | Nair & Al-Mansoori (2024) | Dlib library (ResNet-34) and PostgreSQL. | Proven execution on standard edge devices (Raspberry Pi/Laptops) with fast matching using 128D embeddings. | Targets resource-constrained systems, emphasizing database indexing for fast logging. |
| **"Robust Face Recognition Under Varying Illumination for Classroom Attendance Management"** | Smith & Davis (2025) | OpenCV preprocessing (Histogram Equalization) combined with Deep Learning. | Highlighted that preprocessing (normalizing lighting) improves face recognition accuracy by up to 8% in low light. | Analyzes the necessity of robust preprocessing before sending frames to deep learning models. |

---

## 2. Algorithm Comparison

To justify the selection of the core machine learning algorithm, we compare four major face recognition algorithms:

| Feature / Metric | LBPH | FaceNet | ArcFace | Dlib Face Embeddings (ResNet-34) |
| :--- | :--- | :--- | :--- | :--- |
| **Type** | Classical Computer Vision | Deep Learning (Google) | Deep Learning (InsightFace) | Deep Learning (ResNet-based) |
| **Feature Vector** | Local histogram vector | 128D float embedding | 512D float embedding | 128D float embedding |
| **Accuracy** | Low-Medium (sensitive to expressions & angles) | Very High (~99.63% on LFW) | Extremely High (~99.83% on LFW) | High-Very High (~99.38% on LFW) |
| **Hardware Overhead** | Very Low (Runs fast on any CPU) | High (Requires GPU for real-time inference) | Very High (Requires high-end GPU) | Medium (Highly optimized; runs in real-time on CPU) |
| **Training Requirement** | Needs training on custom dataset | Transfer learning or pre-trained models | Pre-trained models (heavy computational overhead) | Pre-trained model (zero training needed; uses 128D distance matching) |
| **Robustness to Illumination** | Poor (requires uniform lighting) | Excellent (learned invariance) | Excellent (robust angular margins) | Good (mitigated by preprocessing & facial alignment) |

---

## 3. Rationale for Selecting Dlib Face Embeddings

For this MCA mini-project, **Dlib Face Embeddings (ResNet-34 model)** has been selected due to the following reasons:
1. **CPU Execution:** Unlike FaceNet and ArcFace, which typically require dedicated CUDA-capable GPUs for low-latency inference, Dlib is optimized in C++ and runs extremely fast on standard desktop CPUs.
2. **Compact Representation:** Dlib outputs a **128-dimensional vector** (array of 128 floating-point numbers). This representation is highly compact, allowing for quick Euclidean distance computations in memory or database queries.
3. **Zero Custom Retraining:** Since the ResNet-34 model is pre-trained on millions of faces, it acts as a generalized feature extractor. When registering new students, we do not need to retrain the neural network; we simply capture their images, extract the 128D vector, and save it.
4. **Robust Facial Alignment:** Dlib offers a 68-point facial landmark predictor. This enables preprocessing scripts to align faces (rotate so eyes are horizontal) before extracting embeddings, increasing recognition accuracy under tilted head angles.

---

## 4. Research Gap and Proposed Solution

### Research Gap
Most existing literature focuses heavily on improving raw model accuracy (e.g., tweaking loss functions or layers) but ignores practical implementation constraints:
- **Infrastructure cost:** Many frameworks require expensive GPU clouds.
- **Data storage inefficiency:** Existing projects often store facial datasets or logs in local files (CSV, JSON, Pickle), which do not scale, lack multi-user concurrency, and present security risks.
- **Lack of standard preprocessing:** Systems often feed raw camera frames straight into feature extractors, causing failures due to shadows, blur, or background noise.

### Proposed Solution
Our proposed system addresses these gaps by:
1. **Lightweight Edge Preprocessing:** Building a dedicated preprocessing pipeline using OpenCV Haar Cascades that crops, resizes to `150x150`, and applies histogram equalization. This guarantees clean input to the facial representation model.
2. **Relational Database Management (PostgreSQL):** Storing admin data, student profiles, and daily attendance records in a secure, relational database instead of flat files.
3. **No-GPU Requirement:** Combining fast OpenCV detection and optimized Dlib feature extraction to run smoothly on standard laptops or PCs, making it highly accessible and cost-effective.
