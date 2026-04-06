import cv2
import os
import numpy as np
from picamera2 import Picamera2

# --- 1. SETUP FOLDER ---
# This creates the 'templates' folder if it doesn't exist yet
TEMPLATE_DIR = "templates"
if not os.path.exists(TEMPLATE_DIR):
    os.makedirs(TEMPLATE_DIR)
    print(f"Created folder: {TEMPLATE_DIR}")

# --- 2. CAMERA SETUP ---
picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"format": "RGB888", "size": (640, 480)})
picam2.configure(config)
picam2.start()

print("\n--- SHAPE TRAINER UTILITY ---")
print("1. Place your shape in front of the camera.")
print("2. When you see a blue box around it, press 's' on your keyboard.")
print("3. Type the name (e.g., 'star' or 'triangle') in the terminal and hit Enter.")
print("4. Press 'q' to quit when finished.\n")

try:
    while True:
        # Capture frame
        frame = picam2.capture_array()
        
        # Pre-processing to find the shape's outline
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 100, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        display_frame = frame.copy()
        current_roi = None

        for cnt in contours:
            # Ignore small dots/noise
            if cv2.contourArea(cnt) < 2000:
                continue
            
            # Get the bounding box
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Draw a blue rectangle to show what the camera "sees"
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            
            # Store the cropped area in case the user presses 's'
            current_roi = gray[y:y+h, x:x+w]

        # Show the live feed
        cv2.imshow("Trainer - Press 's' to Save", display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        # If 's' is pressed and we have a shape in the box
        if key == ord('s'):
            if current_roi is not None:
                shape_name = input("Enter name for this shape: ").strip()
                if shape_name:
                    filename = f"{TEMPLATE_DIR}/{shape_name}.png"
                    cv2.imwrite(filename, current_roi)
                    print(f"Successfully saved to {filename}")
                else:
                    print("Error: You must provide a name!")
            else:
                print("No shape detected in the blue box!")

        # Quit on 'q'
        if key == ord('q'):
            break

except Exception as e:
    print(f"An error occurred: {e}")

finally:
    # Cleanup
    picam2.stop()
    cv2.destroyAllWindows()
    print("Camera Offline.")
