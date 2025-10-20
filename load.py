import cv2
import serial
import re
import numpy as np
import tensorflow as tf
import csv

# Configurations
SERIAL_PORT = 'COM11'  # Change if needed
BAUD_RATE = 9600
IMG_SIZE = (224, 224)
THRESHOLD = 50
MAX_DISTANCE = 1000
CAM_INDEX = 0
CSV_LOG_FILE = "distance_log.csv"

# Load the TFLite model
interpreter = tf.lite.Interpreter(model_path="distance_model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
print("✅ TFLite model loaded.")

# Extract distance from serial line
def extract_distance(line):
    match = re.search(r'Distance \(mm\):\s*(\d+)', line)
    if match:
        return int(match.group(1))
    return None

# Prediction function
def predict_distance_from_frame(frame):
    img = cv2.resize(frame, IMG_SIZE)
    img = img / 255.0
    img = np.expand_dims(img, axis=0).astype(np.float32)

    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    predicted_distance = output[0][0] * MAX_DISTANCE / 1.6
    return predicted_distance

def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    # Open CSV file for logging
    csv_file = open(CSV_LOG_FILE, mode='w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['True Distance (mm)', 'Predicted Distance (mm)'])

    try:
        with serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1) as ser:
            print(f"📡 Listening on {SERIAL_PORT} for distance values...")

            while True:
                if ser.in_waiting:
                    line = ser.readline().decode('utf-8', errors='ignore').strip()
                    distance = extract_distance(line)
                    if distance is not None:
                        ret, frame = cap.read()
                        if not ret:
                            print("❌ Failed to capture frame.")
                            continue

                        predicted_distance = predict_distance_from_frame(frame)
                        print(f"📷 True: {distance} mm | Predicted: {predicted_distance:.2f} mm")

                        # Log to CSV (only true and predicted distances)
                        csv_writer.writerow([distance, round(predicted_distance, 2)])

                        # Show camera feed with overlay
                        display_frame = frame.copy()
                        cv2.putText(display_frame, f"True: {distance} mm", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                        cv2.putText(display_frame, f"Pred: {predicted_distance:.2f} mm", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

                        cv2.imshow("Live Distance Prediction", display_frame)

                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            print("🛑 Exiting by user.")
                            break
    except serial.SerialException as e:
        print(f"Serial error: {e}")
    finally:
        cap.release()
        csv_file.close()
        cv2.destroyAllWindows()
        print("📴 Camera, serial, and file closed.")

if __name__ == "__main__":
    main()
