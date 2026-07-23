import os
import cv2
import glob

def setup_processed_directories(base_dir, student_folder_name):
    """
    Creates the directory structure for storing processed face datasets.
    Folder structure: dataset/processed/<student_id>_<student_name>
    """
    processed_dir = os.path.join(base_dir, "dataset", "processed", student_folder_name)
    os.makedirs(processed_dir, exist_ok=True)
    return processed_dir

def preprocess_dataset():
    """
    Reads raw images from dataset/raw/, performs face detection,
    crops the face, applies grayscaling and CLAHE (Adaptive Histogram Equalization),
    resizes to 150x150 pixels, and saves to dataset/processed/.
    """
    print("=" * 60)
    print("          FACE RECOGNITION ATTENDANCE SYSTEM          ")
    print("             MODULE: DATA PREPROCESSING               ")
    print("=" * 60)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_root = os.path.join(base_dir, "dataset", "raw")

    if not os.path.exists(raw_root):
        print(f"[ERROR] Raw dataset root folder not found at: {raw_root}")
        print("Please run 'python src/dataset_collection.py' first to collect some data.")
        return

    # Initialize Haar Cascade face detector
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print("[ERROR] Could not load Haar Cascade XML. Check OpenCV installation.")
        return

    # Target dimensions (150x150 matches the default input resolution of Dlib's face ResNet model)
    target_width = 150
    target_height = 150

    # Initialize CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # CLAHE is superior to global histogram equalization because it prevents over-amplification
    # of noise and localized shadows.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    # Retrieve all student directories in raw/
    student_folders = [f for f in os.listdir(raw_root) if os.path.isdir(os.path.join(raw_root, f))]

    if not student_folders:
        print("[WARNING] No student directories found inside dataset/raw/. Collect data first.")
        return

    print(f"[INFO] Found {len(student_folders)} student folder(s) to process.")

    total_images_processed = 0
    total_images_failed = 0

    for folder in student_folders:
        raw_student_dir = os.path.join(raw_root, folder)
        processed_student_dir = setup_processed_directories(base_dir, folder)

        print(f"\n[STUDENT] Processing folder: {folder}")
        
        # Get all image paths in raw folder
        image_paths = glob.glob(os.path.join(raw_student_dir, "*.jpg")) + glob.glob(os.path.join(raw_student_dir, "*.png"))
        
        if not image_paths:
            print(f"  [WARNING] No images (.jpg or .png) found in {raw_student_dir}")
            continue

        print(f"  [INFO] Found {len(image_paths)} raw images. Beginning processing...")

        for idx, img_path in enumerate(image_paths, 1):
            img = cv2.imread(img_path)
            if img is None:
                print(f"  [ERROR] Could not load image: {img_path}")
                total_images_failed += 1
                continue

            # STEP 1: Grayscale Conversion
            # Grayscale is required for Haar Cascades and histogram equalization
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # STEP 2: Face Detection
            # Locate the exact boundary coordinates of the face in the image
            faces = face_cascade.detectMultiScale(
                gray, 
                scaleFactor=1.2, 
                minNeighbors=5, 
                minSize=(80, 80)
            )

            if len(faces) == 0:
                print(f"  [WARNING] No face detected in: {os.path.basename(img_path)}")
                total_images_failed += 1
                continue

            # Select the largest face region if multiple are detected
            (x, y, w, h) = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]

            # STEP 3: Cropping
            # Extract only the face bounding box to eliminate background noise
            face_crop = gray[y:y+h, x:x+w]

            # STEP 4: Histogram Equalization (Contrast Normalization)
            # Correct uneven lighting or shadowing on the face using CLAHE
            equalized_face = clahe.apply(face_crop)

            # STEP 5: Resizing
            # Standardize image dimensions to 150x150 pixels for feature extraction consistency
            resized_face = cv2.resize(equalized_face, (target_width, target_height), interpolation=cv2.INTER_AREA)

            # STEP 6: Save Preprocessed Image
            filename = f"proc_{folder}_{idx:02d}.jpg"
            save_file_path = os.path.join(processed_student_dir, filename)
            
            # Save the preprocessed 150x150 face image
            cv2.imwrite(save_file_path, resized_face)
            total_images_processed += 1

        print(f"  [SUCCESS] Preprocessing completed for {folder}. Processed images saved in dataset/processed/{folder}")

    print("\n" + "=" * 60)
    print("                      SUMMARY REPORT                          ")
    print("=" * 60)
    print(f"Total Images Successfully Preprocessed : {total_images_processed}")
    print(f"Total Images Failed (No Face/Error)    : {total_images_failed}")
    print("=" * 60)
    print("[INFO] Preprocessing pipeline execution completed.")

if __name__ == "__main__":
    preprocess_dataset()
