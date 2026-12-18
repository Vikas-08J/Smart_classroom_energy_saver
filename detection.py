
import cv2
import serial
import time
import torch
from ultralytics import YOLO

# ==================================
# 1. CONFIGURATION
# ==================================

# Mobile phone camera stream URL
CAMERA_URL = "http://10.201.148.29:4747/video"

# Arduino COM port
# Change this to the actual port shown in Device Manager
ARDUINO_PORT = "COM11"

# Serial communication speed
BAUD_RATE = 9600

# Absence threshold (seconds)
ABSENCE_TIME = 6

# YOLO model
MODEL_PATH = "yolov8n.pt"

# Camera connection retry count
MAX_CAMERA_ATTEMPTS = 10


# ==================================
# 2. DEVICE SELECTION
# ==================================

if torch.cuda.is_available():

    DEVICE = 0

    print("CUDA is available!")
    print("Using GPU:", torch.cuda.get_device_name(0))

else:

    DEVICE = "cpu"

    print("CUDA is not available!")
    print("Using CPU instead.")


# ==================================
# 3. INITIALIZATION
# ==================================

arduino = None
cap = None

light_status = False
no_person_since = None

try:

    # Load YOLO model
    print("\nLoading YOLO model...")

    model = YOLO(MODEL_PATH)

    print("Selected inference device:", DEVICE)


    # ==================================
    # 4. ARDUINO CONNECTION
    # ==================================

    print("\nConnecting to Arduino...")

    arduino = serial.Serial(
        port=ARDUINO_PORT,
        baudrate=BAUD_RATE,
        timeout=1
    )

    # Arduino UNO resets when serial connection opens
    time.sleep(2)

    print("Arduino connected!")


    # ==================================
    # 5. CAMERA CONNECTION
    # ==================================

    print("\nConnecting to mobile camera...")

    cap = cv2.VideoCapture(CAMERA_URL)

    if not cap.isOpened():

        raise RuntimeError("Camera connection failed!")

    print("Camera stream opened successfully!")

    # Test camera and receive the first frame
    camera_frame_received = False

    for attempt in range(MAX_CAMERA_ATTEMPTS):

        ret, frame = cap.read()

        if ret and frame is not None:

            print("Frame received successfully!")
            print("Frame dimensions:", frame.shape)

            cv2.imshow("DroidCam Test", frame)
            cv2.waitKey(500)
            cv2.destroyWindow("DroidCam Test")

            camera_frame_received = True

            break

        else:

            print(
                f"Attempt {attempt + 1}: "
                "Unable to receive camera frame"
            )

            time.sleep(1)

    if not camera_frame_received:

        raise RuntimeError(
            "Unable to receive frames after 10 attempts. "
            "Check camera URL and network connection."
        )

    print("\nCamera connected and streaming successfully!")


    # ==================================
    # 6. MAIN DETECTION LOOP
    # ==================================

    print("\nStarting Smart Classroom Detection...")
    print("Press Q to exit.")

    while True:

        ret, frame = cap.read()

        if not ret or frame is None:

            print("Unable to receive camera frame")
            time.sleep(1)
            continue


        # Run YOLO detection using selected device
        results = model(
    frame,
    classes=[0],
    device=DEVICE,
    conf=0.15,
    imgsz=640,
    verbose=False
)


        # Check whether at least one person exists
        person_detected = (
            len(results[0].boxes) > 0
        )

        current_time = time.time()


        # ==================================
        # 7. LIGHT CONTROL LOGIC
        # ==================================

        if person_detected:

            no_person_since = None

            if not light_status:

                arduino.write(b"ON\n")
                arduino.flush()
                light_status = True

                print("Person detected - LIGHT ON")

            status = "PERSON DETECTED - LIGHT ON"

            color = (0, 255, 0)


        else:

            if no_person_since is None:

                no_person_since = current_time

                print("No person detected. Timer started.")

            elapsed_time = current_time - no_person_since

            remaining_time = max(
                0,
                ABSENCE_TIME - elapsed_time
            )

            if elapsed_time >= ABSENCE_TIME:

                if light_status:

                    arduino.write(b"OFF\n")
                    arduino.flush()
                    light_status = False

                    print(
                        "Classroom empty for 60 seconds "
                        "- LIGHT OFF"
                    )

                status = "CLASSROOM EMPTY - LIGHT OFF"

            else:

                status = (
                    f"EMPTY - OFF IN "
                    f"{remaining_time:.0f} SEC"
                )

            color = (0, 0, 255)


        # ==================================
        # 8. DISPLAY DETECTION RESULTS
        # ==================================

        annotated_frame = results[0].plot()

        cv2.putText(
            annotated_frame,
            status,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        # Display selected processing device
        cv2.putText(
            annotated_frame,
            f"PROCESSING: {'GPU' if DEVICE == 0 else 'CPU'}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        cv2.imshow(
            "Smart Classroom Management",
            annotated_frame
        )


        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):

            break


# ==================================
# 9. ERROR HANDLING AND CLEANUP
# ==================================

except Exception as e:

    print("\nERROR:", e)


finally:

    # Turn light OFF before shutting down
    if light_status and arduino is not None:

        if arduino.is_open:

            arduino.write(b"OFF\n")

            print("Light switched OFF during shutdown.")

    # Release camera
    if cap is not None:

        cap.release()

    # Close Arduino connection
    if arduino is not None:

        if arduino.is_open:

            arduino.close()

    cv2.destroyAllWindows()

    print("\nSmart Classroom application stopped.")
