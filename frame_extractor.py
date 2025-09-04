"""
Frame extraction module for converting video clips to comic-style frames.
Extracts 16 evenly spaced frames from video files with optional margin cropping.
"""

import cv2
import os
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
from margin_cropper import MarginCropper


class FrameExtractor:
    """Extracts frames from video files at specified intervals with optional margin cropping."""
    
    def __init__(self, num_frames: int = 16, margin_cropper: Optional[MarginCropper] = None):
        """
        Initialize the frame extractor.
        
        Args:
            num_frames: Number of frames to extract (default: 16)
            margin_cropper: Optional MarginCropper instance for cropping black margins
        """
        self.num_frames = num_frames
        self.margin_cropper = margin_cropper
    
    def extract_frames(
        self, 
        video_path: str, 
        output_dir: str,
        prefix: Optional[str] = None
    ) -> List[str]:
        """
        Extract evenly spaced frames from a video file.
        
        Args:
            video_path: Path to the input video file
            output_dir: Directory to save extracted frames
            prefix: Optional prefix for output filenames
            
        Returns:
            List of paths to saved frame images
        """
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        
        # Create output directory if it doesn't exist
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Open video file
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        if total_frames < self.num_frames:
            raise ValueError(
                f"Video has {total_frames} frames, but {self.num_frames} frames requested"
            )
        
        # Calculate frame indices to extract
        # Ensure last frame is always included
        frame_indices = self._calculate_frame_indices(total_frames)
        
        # Extract frames
        saved_paths = []
        frame_prefix = prefix or video_path.stem
        
        for i, frame_idx in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if ret:
                # Crop margins if cropper is configured
                if self.margin_cropper is not None:
                    h, w = frame.shape[:2]
                    
                    # For first frame, print dimensions for debugging
                    if i == 0:
                        print(f"  Frame dimensions: {w}x{h}")
                        print(f"  Crop margins - L:{self.margin_cropper.left_margin}, R:{self.margin_cropper.right_margin}, T:{self.margin_cropper.top_margin}, B:{self.margin_cropper.bottom_margin}")
                    
                    # Apply the crop directly - the margins should represent the content area
                    # If margins were detected from a reference, they should be valid
                    frame = frame[
                        self.margin_cropper.top_margin:self.margin_cropper.bottom_margin,
                        self.margin_cropper.left_margin:self.margin_cropper.right_margin
                    ]
                    
                    # Check if crop resulted in valid frame
                    if frame.size == 0:
                        print(f"Warning: Crop resulted in empty frame. Frame size: {w}x{h}")
                        # Reset to original frame
                        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                        ret, frame = cap.read()
                
                # Save frame as PNG
                output_path = output_dir / f"{frame_prefix}_frame_{i:03d}.png"
                cv2.imwrite(str(output_path), frame)
                saved_paths.append(str(output_path))
                print(f"Saved frame {i+1}/{self.num_frames}: {output_path.name}")
            else:
                print(f"Warning: Could not read frame at index {frame_idx}")
        
        cap.release()
        
        print(f"Extracted {len(saved_paths)} frames from {video_path.name}")
        return saved_paths
    
    def _calculate_frame_indices(self, total_frames: int) -> List[int]:
        """
        Calculate evenly spaced frame indices, ensuring last frame is included.
        
        Args:
            total_frames: Total number of frames in video
            
        Returns:
            List of frame indices to extract
        """
        # Create evenly spaced indices from 0 to total_frames-1
        # This ensures the last frame (total_frames-1) is always included
        indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        return indices.tolist()
    
    def get_video_info(self, video_path: str) -> dict:
        """
        Get information about a video file.
        
        Args:
            video_path: Path to the video file
            
        Returns:
            Dictionary with video information
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        info = {
            "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "duration_seconds": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS)
        }
        
        cap.release()
        return info


def extract_frames_from_video(
    video_path: str,
    output_dir: str,
    num_frames: int = 16,
    prefix: Optional[str] = None,
    reference_image_for_crop: Optional[str] = None
) -> List[str]:
    """
    Convenience function to extract frames from a video with optional margin cropping.
    
    Args:
        video_path: Path to the input video file
        output_dir: Directory to save extracted frames
        num_frames: Number of frames to extract (default: 16)
        prefix: Optional prefix for output filenames
        reference_image_for_crop: Optional path to reference image for detecting black margins
        
    Returns:
        List of paths to saved frame images
    """
    # Create margin cropper if reference image is provided
    margin_cropper = None
    if reference_image_for_crop:
        margin_cropper = MarginCropper()
        margin_cropper.detect_margins_from_reference(reference_image_for_crop)
    
    extractor = FrameExtractor(num_frames=num_frames, margin_cropper=margin_cropper)
    return extractor.extract_frames(video_path, output_dir, prefix)