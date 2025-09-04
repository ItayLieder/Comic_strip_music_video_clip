"""
Test script to check video dimensions and margin cropping
"""

import cv2
from pathlib import Path

# Test with one of your videos
video_path = "/Users/itay/Documents/comic_gen_data/input_videos/Spy_walking_in_202508251224.mp4"
reference_path = "/Users/itay/Documents/comic_gen_data/reference_with_margins.png"  # Update this path

# Check video dimensions
cap = cv2.VideoCapture(video_path)
if cap.isOpened():
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video dimensions: {width}x{height}")
    
    # Read first frame
    ret, frame = cap.read()
    if ret:
        cv2.imwrite("test_frame_original.png", frame)
        print("Saved test_frame_original.png")
    cap.release()

# Check reference image dimensions if it exists
if Path(reference_path).exists():
    ref_img = cv2.imread(reference_path)
    if ref_img is not None:
        h, w = ref_img.shape[:2]
        print(f"Reference image dimensions: {w}x{h}")