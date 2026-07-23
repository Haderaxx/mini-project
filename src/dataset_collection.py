import os
import cv2
import time

def setup_directories(student_id, student_name):
    """
    Creates the directory structure for storing raw datasets.
    Folder structure: dataset/raw/<student_id>_<student_name>
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(base_dir, "dataset", "raw", f"{student_id}_{student_name}")
    os.makedirs(raw_dir, exist_ok=True)
    return raw_dir

def capture_dataset():
    """
    Captures raw face frames from the system webcam.
    Utilizes Haar Cascades to verify that a face is present in the frame before saving.
    Captures exactly 30 frames to compile the raw dataset.
    """
    print("=" * 60)
    print("          FACE RECOGNITION ATTENDANCE SYSTEM          ")
    print("             MODULE: DATASET COLLECTION               ")
    print("=" * 60)

    # Prompt user for metadata
    student_id = input("Enter Student ID (e.g., MCA2026001): ").strip()
    student_name = input("Enter Student Name (e.g., John_Doe): ").strip().replace(" ", "_")

    if not student_id or not student_name:
        print("[ERROR] Student ID and Name cannot be empty. Exiting.")
        return

    # Set up directory for saving raw images
    save_path = setup_directories(student_id, student_name)
    print(f"\n[INFO] Saving raw captures to: {save_path}")

    # Initialize OpenCV Haar Cascade for real-time face validation
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print("[ERROR] Could not load Haar Cascade XML. Check OpenCV installation.")
        return

    # Initialize webcam video capture
    print("[INFO] Initializing webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("[ERROR] Could not access webcam. Please check if another app is using it.")
        return

    # Camera warmup time
    time.sleep(2.0)
    print("[INFO] Camera warmed up. Stand in front of the camera and look directly at it.")
    print("[INFO] Press 'q' to abort dataset collection.")
    print("[INFO] Starting capture in 3 seconds...")
    for i in range(3, 0, -1):
        print(f"{i}...")
        time.sleep(1)

    count = 0
    max_images = 30
    last_capture_time = time.time()
    capture_delay = 0.2  # 200ms delay between captures for expression/angle variation

    while count < max_images:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame from webcam. Exiting capture.")
            break

        # Create a copy of the frame to draw on; save the original raw frame
        display_frame = frame.copy()
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces in frame
        faces = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.3, 
            minNeighbors=5, 
            minSize=(100, 100)
        )

        # Draw visual markers for the user
        for (x, y, w, h) in faces:
            # Draw green rectangle around detected face
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
        # Draw status overlay on display frame
        cv2.putText(
            display_frame, 
            f"Captured: {count}/{max_images}", 
            (20, 40), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.7, 
            (0, 255, 0), 
            2
        )
        
        # Save a frame if a face is detected and capture_delay has passed
        current_time = time.time()
        if len(faces) > 0 and (current_time - last_capture_time) >= capture_delay:
            count += 1
            img_name = os.path.join(save_path, f"raw_{student_id}_{count:02d}.jpg")
            
            # Save the raw full-resolution frame (untouched)
            cv2.imwrite(img_name, frame)
            print(f"[PROGRESS] Saved raw image {count}/{max_images}: {img_name}")
            
            last_capture_time = current_time

            # Briefly show red border around frame to signal capture event
            cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], display_frame.shape[2]), (0, 0, 255), 10)

        # Display the live video feed
        cv2.imshow("Dataset Collection - Press 'q' to Quit", display_frame)

        # Handle keyboard interrupts
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n[WARNING] Dataset collection aborted by user.")
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()

    if count == max_images:
        print(f"\n[SUCCESS] Successfully collected {max_images} raw images for {student_name} ({student_id})!")
        print(f"You can now run: python src/data_preprocessing.py")
    else:
        print(f"\n[WARNING] Incomplete capture. Only {count}/{max_images} images were saved.")

if __name__ == "__main__":
    capture_dataset()
