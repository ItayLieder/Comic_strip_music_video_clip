"""
Comic border styles module for creating varied panel borders.
Focuses on clean, professional comic book panel borders without gimmicky effects.
"""

import cv2
import numpy as np
from typing import Tuple, Optional
import random


class ComicBorders:
    """Creates varied border styles for comic panels."""
    
    def __init__(self):
        """Initialize border styles."""
        self.styles = [
            'classic',      # Standard black border
            'thick',        # Thicker dramatic border
            'double',       # Double-line border
            'rough',        # Hand-drawn style
            'fade',         # Gradient fade border
            'sharp',        # Angular corners
            'rounded',      # Rounded corners
            'shadow',       # With drop shadow
        ]
    
    def draw_border(
        self,
        image: np.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
        style: str = 'classic',
        thickness: int = 3,
        color: Tuple[int, int, int] = (0, 0, 0),
        panel_index: int = 0
    ) -> None:
        """
        Draw a border around a panel directly on the image.
        
        Args:
            image: The page image to draw on
            x, y: Top-left corner of panel
            width, height: Panel dimensions
            style: Border style to use
            thickness: Base thickness of border
            color: Border color (BGR)
            panel_index: Index of panel for context-aware styling
        """
        if style == 'classic':
            # Standard rectangular border
            cv2.rectangle(image, (x, y), (x + width, y + height), color, thickness)
            
        elif style == 'thick':
            # Thicker border for emphasis
            cv2.rectangle(image, (x, y), (x + width, y + height), color, thickness * 2)
            
        elif style == 'double':
            # Double-line border
            cv2.rectangle(image, (x, y), (x + width, y + height), color, thickness)
            # Inner border
            offset = thickness + 3
            cv2.rectangle(image, 
                         (x + offset, y + offset), 
                         (x + width - offset, y + height - offset), 
                         color, thickness // 2)
            
        elif style == 'rough':
            # Hand-drawn style with slight irregularities
            self._draw_rough_border(image, x, y, width, height, color, thickness)
            
        elif style == 'fade':
            # Gradient fade border (darker at edges)
            self._draw_fade_border(image, x, y, width, height, color, thickness)
            
        elif style == 'sharp':
            # Angular corners with diagonal cuts
            self._draw_sharp_border(image, x, y, width, height, color, thickness)
            
        elif style == 'rounded':
            # Rounded corners
            self._draw_rounded_border(image, x, y, width, height, color, thickness)
            
        elif style == 'shadow':
            # Border with drop shadow
            self._draw_shadow_border(image, x, y, width, height, color, thickness)
        else:
            # Default to classic
            cv2.rectangle(image, (x, y), (x + width, y + height), color, thickness)
    
    def _draw_rough_border(self, image, x, y, width, height, color, thickness):
        """Draw a hand-drawn style rough border."""
        # Add slight randomness to make it look hand-drawn
        points = []
        
        # Top edge with wobble
        for i in range(0, width, 20):
            wobble = random.randint(-2, 2)
            points.append([x + i, y + wobble])
        points.append([x + width, y])
        
        # Right edge with wobble
        for i in range(0, height, 20):
            wobble = random.randint(-2, 2)
            points.append([x + width + wobble, y + i])
        points.append([x + width, y + height])
        
        # Bottom edge with wobble
        for i in range(width, 0, -20):
            wobble = random.randint(-2, 2)
            points.append([x + i, y + height + wobble])
        points.append([x, y + height])
        
        # Left edge with wobble
        for i in range(height, 0, -20):
            wobble = random.randint(-2, 2)
            points.append([x + wobble, y + i])
        
        # Draw the rough border
        points = np.array(points, dtype=np.int32)
        cv2.polylines(image, [points], True, color, thickness)
    
    def _draw_fade_border(self, image, x, y, width, height, color, thickness):
        """Draw a border with gradient fade effect."""
        # Create gradient masks for each edge
        fade_width = thickness * 3
        
        # Top edge gradient
        for i in range(fade_width):
            alpha = 1.0 - (i / fade_width)
            fade_color = tuple(int(c * alpha) for c in color)
            cv2.line(image, (x, y + i), (x + width, y + i), fade_color, 1)
        
        # Bottom edge gradient
        for i in range(fade_width):
            alpha = 1.0 - (i / fade_width)
            fade_color = tuple(int(c * alpha) for c in color)
            cv2.line(image, (x, y + height - i), (x + width, y + height - i), fade_color, 1)
        
        # Left edge gradient
        for i in range(fade_width):
            alpha = 1.0 - (i / fade_width)
            fade_color = tuple(int(c * alpha) for c in color)
            cv2.line(image, (x + i, y), (x + i, y + height), fade_color, 1)
        
        # Right edge gradient
        for i in range(fade_width):
            alpha = 1.0 - (i / fade_width)
            fade_color = tuple(int(c * alpha) for c in color)
            cv2.line(image, (x + width - i, y), (x + width - i, y + height), fade_color, 1)
    
    def _draw_sharp_border(self, image, x, y, width, height, color, thickness):
        """Draw border with sharp angular corners."""
        corner_cut = 20  # Size of corner cuts
        
        points = np.array([
            [x + corner_cut, y],
            [x + width - corner_cut, y],
            [x + width, y + corner_cut],
            [x + width, y + height - corner_cut],
            [x + width - corner_cut, y + height],
            [x + corner_cut, y + height],
            [x, y + height - corner_cut],
            [x, y + corner_cut]
        ], dtype=np.int32)
        
        cv2.polylines(image, [points], True, color, thickness)
    
    def _draw_rounded_border(self, image, x, y, width, height, color, thickness):
        """Draw border with rounded corners."""
        radius = 15
        
        # Draw straight lines
        cv2.line(image, (x + radius, y), (x + width - radius, y), color, thickness)
        cv2.line(image, (x + radius, y + height), (x + width - radius, y + height), color, thickness)
        cv2.line(image, (x, y + radius), (x, y + height - radius), color, thickness)
        cv2.line(image, (x + width, y + radius), (x + width, y + height - radius), color, thickness)
        
        # Draw corner arcs
        cv2.ellipse(image, (x + radius, y + radius), (radius, radius), 180, 0, 90, color, thickness)
        cv2.ellipse(image, (x + width - radius, y + radius), (radius, radius), 270, 0, 90, color, thickness)
        cv2.ellipse(image, (x + width - radius, y + height - radius), (radius, radius), 0, 0, 90, color, thickness)
        cv2.ellipse(image, (x + radius, y + height - radius), (radius, radius), 90, 0, 90, color, thickness)
    
    def _draw_shadow_border(self, image, x, y, width, height, color, thickness):
        """Draw border with drop shadow effect."""
        shadow_offset = 5
        shadow_color = (128, 128, 128)  # Gray shadow
        
        # Draw shadow first (offset to bottom-right)
        cv2.rectangle(image, 
                     (x + shadow_offset, y + shadow_offset), 
                     (x + width + shadow_offset, y + height + shadow_offset), 
                     shadow_color, thickness)
        
        # Draw main border
        cv2.rectangle(image, (x, y), (x + width, y + height), color, thickness)
    
    def get_style_for_panel(self, panel_index: int, total_panels: int = 16) -> str:
        """
        Get appropriate border style based on panel position and narrative flow.
        
        Args:
            panel_index: Index of current panel (0-based)
            total_panels: Total number of panels
            
        Returns:
            Border style name
        """
        # First panel - establishing shot
        if panel_index == 0:
            return 'thick'
        
        # Last panel - conclusion
        elif panel_index == total_panels - 1:
            return 'double'
        
        # Action panels (middle section)
        elif total_panels // 3 <= panel_index < 2 * total_panels // 3:
            return random.choice(['sharp', 'rough'])
        
        # Climax panels (near the end)
        elif panel_index >= total_panels - 4:
            return 'shadow'
        
        # Regular panels
        else:
            return random.choice(['classic', 'rounded', 'fade'])
    
    def get_thickness_for_panel(self, panel_index: int, base_thickness: int = 3) -> int:
        """
        Get appropriate border thickness based on panel importance.
        
        Args:
            panel_index: Index of current panel
            base_thickness: Base thickness value
            
        Returns:
            Adjusted thickness
        """
        # Key panels get thicker borders
        if panel_index in [0, 7, 11, 15]:  # Key story moments
            return base_thickness + 2
        # Transition panels get thinner borders
        elif panel_index in [3, 8, 12]:
            return max(1, base_thickness - 1)
        else:
            return base_thickness