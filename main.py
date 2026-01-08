import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque

# --- CONFIGURATION ---
VIDEO_PATH = 'test.mov' # Your video file
MODEL_PATH = 'best.pt'   # <--- YOUR NEW CUSTOM MODEL
CONFIDENCE_THRESHOLD = 0.6           # If AI is 50% sure, we trust it
# ---------------------

# Load your custom model
print(f"Loading custom model: {MODEL_PATH}...")
model = YOLO(MODEL_PATH)

def is_moving_down(path):
    """Check if the ball is moving downwards based on recent history."""
    if len(path) < 3: return False
    # Compare current Y (newest) with older Y. Higher Y = Lower on screen.
    return path[-1][1] > path[-3][1] + 5  # +5 buffer to ignore jitter

def run_app():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: Cannot open {VIDEO_PATH}")
        return

    # 1. Manual Hoop Setup
    ret, first_frame = cap.read()
    if not ret: return
    
    print("--- INSTRUCTIONS ---")
    print("1. Draw a box around the HOOP NET.")
    print("2. Press ENTER or SPACE to confirm.")
    print("--------------------")
    
    # Let user draw the box
    r = cv2.selectROI("Setup: Draw Hoop Box", first_frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Setup: Draw Hoop Box")
    
    hoop_box = {
        'x1': int(r[0]), 'y1': int(r[1]),
        'x2': int(r[0]+r[2]), 'y2': int(r[1]+r[3])
    }
    
    # Variables for game logic
    ball_path = deque(maxlen=15)
    score = 0
    cooldown = 0 # Prevents double-counting the same shot

    while True:
        ret, frame = cap.read()
        if not ret: break

        # 2. Run AI Inference
        # conf=0.5 uses your high accuracy to filter out garbage
        results = model.track(frame, persist=True, conf=CONFIDENCE_THRESHOLD, verbose=False)

        # Draw Hoop (Green Box)
        cv2.rectangle(frame, (hoop_box['x1'], hoop_box['y1']), 
                      (hoop_box['x2'], hoop_box['y2']), (0, 255, 0), 2)

        # 3. Process Detections
        if results[0].boxes.id is not None:
            # Get the boxes (x1, y1, x2, y2) and IDs
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().numpy()

            # We only care about the first ball detected (simplifies logic)
            # Since your model is 90% accurate, there usually is only one valid ball.
            x1, y1, x2, y2 = boxes[0]
            ball_id = track_ids[0]
            
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            
            ball_path.append((cx, cy))

            # Visuals: Draw Ball and Trail
            cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)
            for i in range(1, len(ball_path)):
                cv2.line(frame, ball_path[i-1], ball_path[i], (0, 0, 255), 2)

            # 4. SCORING LOGIC
            if cooldown > 0:
                cooldown -= 1
            else:
                # Check if center of ball is inside hoop box
                in_x = hoop_box['x1'] < cx < hoop_box['x2']
                in_y = hoop_box['y1'] < cy < hoop_box['y2']
                
                if in_x and in_y and is_moving_down(ball_path):
                    score += 1
                    cooldown = 30 # Wait 30 frames before counting again
                    print(f"✅ BASKET! Total: {score}")
                    
                    # Visual effect for scoring
                    cv2.rectangle(frame, (0,0), (frame.shape[1], frame.shape[0]), (0,255,0), 10)

        # Display Scoreboard
        cv2.putText(frame, f"SCORE: {score}", (50, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 4)

        cv2.imshow("HomeCourt Clone", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_app()