from ultralytics import YOLO
import cv2
import numpy as np
import torch
import time
from sort.sort import *
from util import get_car, read_license_plate, write_csv

# ============ OPTIMIZATION SETTINGS ============
FRAME_SKIP = 5  # Process every 5th frame (adjust: lower=more accurate, higher=faster)
MIN_PLATE_CONFIDENCE = 0.5  # Only process high-confidence plate detections
# ===============================================

print("=" * 60)
print("OPTIMIZED LICENSE PLATE RECOGNITION")
print("=" * 60)

# Check GPU availability
gpu_available = torch.cuda.is_available()
print(f"GPU Available: {gpu_available}")
if gpu_available:
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️  WARNING: Running on CPU - this will be slower")
    print(f"   Using FRAME_SKIP={FRAME_SKIP} to compensate")
print("=" * 60)

results = {}
mot_tracker = Sort()

# Load models (verbose=False to reduce output clutter)
print("\nLoading models...")
coco_model = YOLO('yolov8n.pt')
license_plate_detector = YOLO('license_plate_detector.pt')
print("✓ Models loaded successfully")

# Load video and get properties
cap = cv2.VideoCapture('./sample.mp4')
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
duration = total_frames / fps if fps > 0 else 0
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"\nVideo Information:")
print(f"  Resolution: {width}x{height}")
print(f"  Total frames: {total_frames}")
print(f"  FPS: {fps}")
print(f"  Duration: {duration:.1f} seconds")
print(f"  Frames to process: ~{total_frames // FRAME_SKIP}")
print("=" * 60)

vehicles = [2, 3, 5, 7]  # car, motorcycle, bus, truck

# Timing
start_time = time.time()
frame_nmr = -1
ret = True
processed_count = 0
plates_detected = 0

print("\nProcessing video... (press Ctrl+C to stop)\n")

while ret:
    frame_nmr += 1
    ret, frame = cap.read()
    
    if not ret:
        break
    
    # OPTIMIZATION: Skip frames for faster processing
    if frame_nmr % FRAME_SKIP != 0:
        continue
    
    processed_count += 1
    
    # Progress indicator (every 20 processed frames)
    if processed_count % 20 == 0:
        elapsed = time.time() - start_time
        progress = (frame_nmr / total_frames) * 100
        fps_processing = processed_count / elapsed if elapsed > 0 else 0
        remaining_frames = (total_frames - frame_nmr) / FRAME_SKIP
        eta_seconds = remaining_frames / fps_processing if fps_processing > 0 else 0
        
        print(f"Frame {frame_nmr:4d}/{total_frames} ({progress:5.1f}%) | "
              f"Processed: {processed_count:4d} | "
              f"Speed: {fps_processing:4.1f} fps | "
              f"Plates: {plates_detected:3d} | "
              f"ETA: {eta_seconds:5.1f}s")
    
    results[frame_nmr] = {}
    
    # Detect vehicles (verbose=False reduces console spam)
    detections = coco_model(frame, verbose=False)[0]
    detections_ = []
    for detection in detections.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = detection
        if int(class_id) in vehicles:
            detections_.append([x1, y1, x2, y2, score])
    
    # Track vehicles (handle empty detections)
    if len(detections_) > 0:
        track_ids = mot_tracker.update(np.asarray(detections_))
    else:
        track_ids = np.empty((0, 5))
    
    # Detect license plates
    license_plates = license_plate_detector(frame, verbose=False)[0]
    for license_plate in license_plates.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = license_plate
        
        # OPTIMIZATION: Skip low-confidence detections to save OCR time
        if score < MIN_PLATE_CONFIDENCE:
            continue
        
        # Assign license plate to car
        xcar1, ycar1, xcar2, ycar2, car_id = get_car(license_plate, track_ids)
        
        if car_id != -1:
            # Crop license plate
            license_plate_crop = frame[int(y1):int(y2), int(x1):int(x2), :]
            
            # OPTIMIZATION: Skip tiny crops (likely false detections)
            if license_plate_crop.shape[0] < 20 or license_plate_crop.shape[1] < 40:
                continue
            
            # Process license plate
            license_plate_crop_gray = cv2.cvtColor(license_plate_crop, cv2.COLOR_BGR2GRAY)
            _, license_plate_crop_thresh = cv2.threshold(
                license_plate_crop_gray, 64, 255, cv2.THRESH_BINARY_INV
            )
            
            # Read license plate number (THIS IS THE SLOW PART)
            license_plate_text, license_plate_text_score = read_license_plate(
                license_plate_crop_thresh
            )
            
            if license_plate_text is not None:
                plates_detected += 1
                results[frame_nmr][car_id] = {
                    'car': {'bbox': [xcar1, ycar1, xcar2, ycar2]},
                    'license_plate': {
                        'bbox': [x1, y1, x2, y2],
                        'text': license_plate_text,
                        'bbox_score': score,
                        'text_score': license_plate_text_score
                    }
                }

# Cleanup
cap.release()
total_time = time.time() - start_time

print("\n" + "=" * 60)
print("PROCESSING COMPLETE!")
print("=" * 60)
print(f"Total time: {total_time:.1f}s ({total_time/60:.2f} minutes)")
print(f"Frames processed: {processed_count} / {total_frames}")
print(f"Processing speed: {processed_count/total_time:.1f} fps")
print(f"License plates detected: {plates_detected}")
print(f"\nWriting results to test.csv...")

# Write results
write_csv(results, './test.csv')

print("✓ Results saved to test.csv")
print(f"✓ Next step: Run 'python add_missing_data.py'")
print("=" * 60)