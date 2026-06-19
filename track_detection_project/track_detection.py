import cv2
import numpy as np
import os
from openpyxl import Workbook, load_workbook

EXCEL_FILE = "track_results.xlsx"

# Check if the Excel file exists; if not, create it
if not os.path.exists(EXCEL_FILE):
    wb = Workbook()
    ws = wb.active
    ws.title = "Results"
    ws.append(["Image Name", "Detection Result"])
    wb.save(EXCEL_FILE)
else:
    wb = load_workbook(EXCEL_FILE)
    ws = wb.active

# Path to images
IMAGE_FOLDER = "images"

def detect_crack(image_path):
    """Detect if the railway track has a crack using edge analysis from image file."""
    image = cv2.imread(image_path)
    if image is None:
        return "Invalid Image"

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)

    # Count non-zero pixels in the edged image (edges)
    edge_count = cv2.countNonZero(edged)

    # Heuristic: If too many edges, assume crack
    if edge_count > 3000:
        return "crack"
    else:
        return "no crack"

def detect_crack_from_frame(frame):
    """Detect if the live camera frame has a crack using edge analysis."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)

    edge_count = cv2.countNonZero(edged)

    if edge_count > 3000:
        return "crack", edged
    else:
        return "no crack", edged

def process_all_images():
    for file_name in os.listdir(IMAGE_FOLDER):
        if file_name.lower().endswith((".jpg", ".jpeg", ".png")):
            full_path = os.path.join(IMAGE_FOLDER, file_name)
            result = detect_crack(full_path)
            print(f"{file_name} → {result}")
            ws.append([file_name, result])

    wb.save(EXCEL_FILE)
    print(" Results have been recorded in 'track_results.xlsx'")

# Uncomment the line below if you want to process images in folder
# process_all_images()

# Initialize webcam
cap = cv2.VideoCapture(0)

# Check if the webcam is opened successfully
if not cap.isOpened():
    print(" Cannot open webcam")
    exit()
else:
    print(" Webcam successfully opened")

print(" Starting live crack detection. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    
    if not ret:
        print(" Failed to grab frame")
        break
    else:
        print(" Frame successfully captured")
    
    # Perform crack detection on the frame
    result, edged = detect_crack_from_frame(frame)

    # Display the detection result on the video frame
    cv2.putText(frame, f"Detection: {result}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if result == "no crack" else (0, 0, 255), 2)

    # Show the live camera feed
    cv2.imshow("Live Camera", frame)
    cv2.imshow("Detected Edges", edged)

    # Exit loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Quitting the live detection.")
        break

# Release the camera and close the OpenCV windows
cap.release()
cv2.destroyAllWindows()

