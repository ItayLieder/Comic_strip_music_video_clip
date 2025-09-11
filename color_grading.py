"""
Color grading module for comic book styling.
Applies different color moods and atmospheres to comic panels.
"""

import cv2
import numpy as np
from typing import Tuple, Dict


class ColorGrading:
    """Applies color grading effects for comic book moods."""
    
    def __init__(self):
        """Initialize color grading presets."""
        self.presets = {
            'noir': {
                'description': 'Classic black and white with blue tints',
                'contrast': 1.3,
                'brightness': -10,
                'saturation': 0.2,
                'tint': (0.1, 0.1, 0.3)  # Blue tint
            },
            'spy_thriller': {
                'description': 'Cold blue-green spy movie look',
                'contrast': 1.2,
                'brightness': -5,
                'saturation': 0.8,
                'tint': (0.0, 0.15, 0.2)  # Blue-green tint
            },
            'warm_action': {
                'description': 'Warm orange-yellow action scenes',
                'contrast': 1.4,
                'brightness': 5,
                'saturation': 1.2,
                'tint': (0.2, 0.15, 0.0)  # Orange-yellow tint
            },
            'vintage': {
                'description': 'Faded vintage comic book colors',
                'contrast': 0.9,
                'brightness': 10,
                'saturation': 0.7,
                'tint': (0.15, 0.1, 0.05)  # Sepia-like
            },
            'dramatic': {
                'description': 'High contrast dramatic scenes',
                'contrast': 1.6,
                'brightness': 0,
                'saturation': 1.1,
                'tint': (0.05, 0.0, 0.1)  # Slight purple tint
            },
            'flashback': {
                'description': 'Desaturated flashback scenes',
                'contrast': 0.8,
                'brightness': 15,
                'saturation': 0.4,
                'tint': (0.1, 0.1, 0.1)  # Neutral gray tint
            },
            'night': {
                'description': 'Dark nighttime scenes',
                'contrast': 1.3,
                'brightness': -20,
                'saturation': 0.6,
                'tint': (0.0, 0.05, 0.2)  # Dark blue tint
            },
            'natural': {
                'description': 'Clean natural colors',
                'contrast': 1.0,
                'brightness': 0,
                'saturation': 1.0,
                'tint': (0.0, 0.0, 0.0)  # No tint
            }
        }
    
    def apply_grading(
        self, 
        image: np.ndarray, 
        preset: str = 'natural',
        intensity: float = 1.0
    ) -> np.ndarray:
        """
        Apply color grading to an image.
        
        Args:
            image: Input image (BGR format)
            preset: Color grading preset name
            intensity: Strength of effect (0.0 to 1.0)
            
        Returns:
            Color graded image
        """
        if preset not in self.presets:
            return image
        
        settings = self.presets[preset]
        result = image.copy()
        
        # Apply brightness adjustment
        brightness = settings['brightness'] * intensity
        if brightness != 0:
            result = cv2.convertScaleAbs(result, alpha=1, beta=brightness)
        
        # Apply contrast adjustment
        contrast = 1.0 + (settings['contrast'] - 1.0) * intensity
        if contrast != 1.0:
            result = cv2.convertScaleAbs(result, alpha=contrast, beta=0)
        
        # Apply saturation adjustment
        saturation = 1.0 + (settings['saturation'] - 1.0) * intensity
        if saturation != 1.0:
            # Convert to HSV for saturation adjustment
            hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] = hsv[:, :, 1] * saturation
            hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
            result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        
        # Apply color tint
        tint = settings['tint']
        if any(t != 0 for t in tint):
            # Create tint overlay
            overlay = np.full_like(result, (
                int(tint[0] * 255 * intensity),
                int(tint[1] * 255 * intensity), 
                int(tint[2] * 255 * intensity)
            ), dtype=np.uint8)
            
            # Blend tint with image
            result = cv2.addWeighted(result, 0.8, overlay, 0.2, 0)
        
        return result
    
    def get_panel_grading(self, panel_index: int, total_panels: int = 16) -> str:
        """
        Get appropriate color grading for a panel based on its narrative position.
        
        Args:
            panel_index: Index of current panel (0-based)
            total_panels: Total number of panels
            
        Returns:
            Preset name for this panel
        """
        # First panel - establishing shot
        if panel_index == 0:
            return 'natural'
        
        # Early panels - build tension
        elif panel_index < 4:
            return 'spy_thriller'
        
        # Middle panels - action
        elif panel_index < 8:
            return 'warm_action'
        
        # Building to climax
        elif panel_index < 12:
            return 'dramatic'
        
        # Climax panels
        elif panel_index < 15:
            return 'noir'
        
        # Final panel - resolution
        else:
            return 'vintage'
    
    def apply_limited_palette(
        self, 
        image: np.ndarray, 
        colors: int = 8
    ) -> np.ndarray:
        """
        Apply limited color palette for authentic comic book look.
        
        Args:
            image: Input image
            colors: Number of colors in palette
            
        Returns:
            Image with limited color palette
        """
        # Reshape image to be a list of pixels
        data = image.reshape((-1, 3))
        data = np.float32(data)
        
        # Apply k-means clustering to reduce colors
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(data, colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        # Convert back to uint8 and reshape to original image shape
        centers = np.uint8(centers)
        result = centers[labels.flatten()]
        result = result.reshape(image.shape)
        
        return result
    
    def apply_vintage_comic_look(self, image: np.ndarray) -> np.ndarray:
        """
        Apply vintage comic book printing look with color separation.
        
        Args:
            image: Input image
            
        Returns:
            Vintage comic styled image
        """
        # Apply limited palette first
        result = self.apply_limited_palette(image, colors=12)
        
        # Add slight color separation effect
        height, width = result.shape[:2]
        
        # Slightly offset red and blue channels for print registration effect
        red_channel = result[:, :, 2].copy()
        blue_channel = result[:, :, 0].copy()
        
        # Shift channels slightly
        M_red = np.float32([[1, 0, 1], [0, 1, 0]])
        M_blue = np.float32([[1, 0, -1], [0, 1, 0]])
        
        red_shifted = cv2.warpAffine(red_channel, M_red, (width, height))
        blue_shifted = cv2.warpAffine(blue_channel, M_blue, (width, height))
        
        result[:, :, 2] = red_shifted
        result[:, :, 0] = blue_shifted
        
        # Add slight paper texture noise
        noise = np.random.normal(0, 5, result.shape).astype(np.int16)
        result = np.clip(result.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        return result
    
    def get_mood_description(self, preset: str) -> str:
        """Get description of a color grading preset."""
        return self.presets.get(preset, {}).get('description', 'Unknown preset')