import serial
import cv2
import time
import os
import re

# Configurations
SERIAL_PORT = 'COM8'  # Replace with your actual COM port
BAUD_RATE = 9600
CAPTURE_DURATION = 30  # seconds
FRAME_WIDTH = 1920      # Max width to try
FRAME_HEIGHT = 1080     # Max height to try
EXTRA_HEIGHT = 200      # Extra pixels added downward to the camera window
IMAGE_DIR = "captured_images"

def extract_distance(line):
    match = re.search(r'Distance \(mm\):\s*(\d+)', line)
    if match:
        return match.group(1)
    return None

def main():
    os.makedirs(IMAGE_DIR, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    # Attempt to set max resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # Verify if the camera accepted the resolution
    actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print(f"Camera resolution set to: {actual_width}x{actual_height}")

    try:
        with serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1) as ser:
            print(f"Listening on {SERIAL_PORT} for distance values...")

            start_time = time.time()
            image_counter = 1

            while (time.time() - start_time) < CAPTURE_DURATION:
                if ser.in_waiting:
                    line = ser.readline().decode('utf-8', errors='ignore').strip()
                    distance = extract_distance(line)
                    if distance:
                        filename = f"{image_counter}_{distance}.jpg"
                        filepath = os.path.join(IMAGE_DIR, filename)

                        ret, frame = cap.read()
                        if ret:
                            cv2.imwrite(filepath, frame)
                            print(f"Saved: {filepath}")
                            image_counter += 1

                            cv2.imshow("Camera Feed", frame)
                            cv2.resizeWindow("Camera Feed", int(actual_width), int(actual_height + EXTRA_HEIGHT))

                            if cv2.waitKey(1) & 0xFF == ord('q'):
                                print("Quitting early by user.")
                                break
                        else:
                            print("Error: Failed to capture frame.")
    except serial.SerialException as e:
        print(f"Serial error: {e}")
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Capture session finished.")

if __name__ == "__main__":
    main()
