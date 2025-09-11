"""
Module for detecting and cropping black margins from video frames.
Uses a reference image to determine margin sizes and applies the same crop to all frames.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List


class MarginCropper:
    """Detects and crops black margins from images based on a reference image."""
    
    def __init__(self, reference_image_path: Optional[str] = None):
        """
        Initialize the margin cropper.
        
        Args:
            reference_image_path: Path to reference image with black margins
        """
        self.left_margin = 0
        self.right_margin = 0
        self.top_margin = 0
        self.bottom_margin = 0
        
        if reference_image_path:
            self.detect_margins_from_reference(reference_image_path)
    
    def detect_margins_from_reference(
        self, 
        reference_path: str,
        black_threshold: int = 50,
        min_black_ratio: float = 0.85
    ) -> Tuple[int, int, int, int]:
        """
        Detect black margins from a reference image.
        
        Args:
            reference_path: Path to reference image
            black_threshold: Pixel value threshold for considering a pixel as black (0-255)
            min_black_ratio: Minimum ratio of black pixels to consider a column/row as margin
            
        Returns:
            Tuple of (left, right, top, bottom) margin sizes in pixels
        """
        # Read reference image
        img = cv2.imread(str(reference_path))
        if img is None:
            raise ValueError(f"Could not read reference image: {reference_path}")
        
        height, width = img.shape[:2]
        
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Detect left margin
        self.left_margin = self._find_vertical_margin(
            gray, 
            start=0, 
            end=width//2, 
            step=1,
            black_threshold=black_threshold,
            min_black_ratio=min_black_ratio
        )
        
        # Detect right margin (find where content ends from the right)
        right_content_end = self._find_vertical_margin(
            gray, 
            start=width-1, 
            end=width//2, 
            step=-1,
            black_threshold=black_threshold,
            min_black_ratio=min_black_ratio
        )
        self.right_margin = right_content_end  # This is where content ends from the left
        
        # Detect top margin
        self.top_margin = self._find_horizontal_margin(
            gray,
            start=0,
            end=height//2,
            step=1,
            black_threshold=black_threshold,
            min_black_ratio=min_black_ratio
        )
        
        # Detect bottom margin (find where content ends from the bottom)
        bottom_content_end = self._find_horizontal_margin(
            gray,
            start=height-1,
            end=height//2,
            step=-1,
            black_threshold=black_threshold,
            min_black_ratio=min_black_ratio
        )
        self.bottom_margin = bottom_content_end  # This is where content ends from the top
        
        # Calculate the margins we detected
        detected_left = self.left_margin
        detected_right = width - self.right_margin
        detected_top = self.top_margin
        detected_bottom = height - self.bottom_margin
        
        print(f"Original detected margins from reference image ({width}x{height}):")
        print(f"  Left: {detected_left}px, Right: {detected_right}px, Top: {detected_top}px, Bottom: {detected_bottom}px")
        
        # Only crop horizontal margins (left/right black bars)
        # NEVER crop vertical margins - preserve full height
        self.left_margin = detected_left
        self.right_margin = width - detected_right
        
        # Never crop top/bottom - preserve full vertical content
        self.top_margin = 0
        self.bottom_margin = height
        
        print(f"Adjusted margins (focus on horizontal black bars):")
        print(f"  Left: {self.left_margin}px, Right crop at: {self.right_margin}px")
        print(f"  Top: {self.top_margin}px, Bottom crop at: {self.bottom_margin}px")
        print(f"  Content area: [{self.left_margin}:{self.right_margin}, {self.top_margin}:{self.bottom_margin}]")
        
        return (self.left_margin, self.right_margin, self.top_margin, self.bottom_margin)
    
    def _find_vertical_margin(
        self,
        gray_img: np.ndarray,
        start: int,
        end: int,
        step: int,
        black_threshold: int,
        min_black_ratio: float
    ) -> int:
        """Find vertical margin (left or right) by scanning columns."""
        height = gray_img.shape[0]
        
        for x in range(start, end, step):
            column = gray_img[:, x]
            black_pixels = np.sum(column <= black_threshold)
            black_ratio = black_pixels / height
            
            # If this column is not mostly black, we've found the edge
            if black_ratio < min_black_ratio:
                return x if step > 0 else x + 1
        
        return end
    
    def _find_horizontal_margin(
        self,
        gray_img: np.ndarray,
        start: int,
        end: int,
        step: int,
        black_threshold: int,
        min_black_ratio: float
    ) -> int:
        """Find horizontal margin (top or bottom) by scanning rows."""
        width = gray_img.shape[1]
        
        for y in range(start, end, step):
            row = gray_img[y, :]
            black_pixels = np.sum(row <= black_threshold)
            black_ratio = black_pixels / width
            
            # If this row is not mostly black, we've found the edge
            if black_ratio < min_black_ratio:
                return y if step > 0 else y + 1
        
        return end
    
    def crop_image(self, image_path: str, output_path: Optional[str] = None) -> np.ndarray:
        """
        Crop margins from a single image.
        
        Args:
            image_path: Path to input image
            output_path: Optional path to save cropped image
            
        Returns:
            Cropped image as numpy array
        """
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        # Apply crop
        cropped = img[
            self.top_margin:self.bottom_margin,
            self.left_margin:self.right_margin
        ]
        
        # Save if output path provided
        if output_path:
            cv2.imwrite(str(output_path), cropped)
        
        return cropped
    
    def crop_batch(
        self,
        input_dir: str,
        output_dir: str,
        pattern: str = "*.png"
    ) -> List[str]:
        """
        Crop margins from all images in a directory.
        
        Args:
            input_dir: Directory containing images to crop
            output_dir: Directory to save cropped images
            pattern: Glob pattern for finding images
            
        Returns:
            List of paths to cropped images
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        cropped_paths = []
        image_files = sorted(input_path.glob(pattern))
        
        for img_file in image_files:
            output_file = output_path / img_file.name
            try:
                self.crop_image(str(img_file), str(output_file))
                cropped_paths.append(str(output_file))
                print(f"Cropped: {img_file.name}")
            except Exception as e:
                print(f"Error cropping {img_file.name}: {e}")
        
        return cropped_paths
    
    def get_crop_dimensions(self) -> Tuple[int, int]:
        """
        Get the dimensions of the cropped area.
        
        Returns:
            Tuple of (width, height) of cropped area
        """
        width = self.right_margin - self.left_margin
        height = self.bottom_margin - self.top_margin
        return (width, height)


def detect_and_crop_margins(
    reference_image: str,
    input_dir: str,
    output_dir: str,
    pattern: str = "*.png"
) -> List[str]:
    """
    Convenience function to detect margins from reference and crop all images.
    
    Args:
        reference_image: Path to reference image with black margins
        input_dir: Directory containing images to crop
        output_dir: Directory to save cropped images
        pattern: Glob pattern for finding images
        
    Returns:
        List of paths to cropped images
    """
    cropper = MarginCropper(reference_image)
    return cropper.crop_batch(input_dir, output_dir, pattern)