"""
Comic book visual effects module for adding authentic comic strip styling.
Includes speech bubbles, action lines, halftone effects, and dramatic panel shapes.
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import Tuple, List, Optional, Dict
import math


class ComicEffects:
    """Applies comic book style effects to images and panels."""
    
    def __init__(self):
        """Initialize comic effects with default styles."""
        self.bubble_styles = {
            'speech': {'color': (255, 255, 255), 'border': (0, 0, 0), 'tail': True},
            'thought': {'color': (255, 255, 255), 'border': (0, 0, 0), 'tail': False, 'cloud': True},
            'shout': {'color': (255, 255, 0), 'border': (255, 0, 0), 'jagged': True},
            'whisper': {'color': (240, 240, 240), 'border': (128, 128, 128), 'dashed': True}
        }
        
    def add_speech_bubble(
        self, 
        image: np.ndarray,
        position: Tuple[int, int],
        size: Tuple[int, int] = (150, 80),
        style: str = 'speech',
        tail_position: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Add a speech bubble to an image.
        
        Args:
            image: Input image
            position: (x, y) position for bubble center
            size: (width, height) of bubble
            style: Type of bubble ('speech', 'thought', 'shout', 'whisper')
            tail_position: Where the tail points to (for character's mouth)
        """
        img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        
        x, y = position
        w, h = size
        bubble_style = self.bubble_styles.get(style, self.bubble_styles['speech'])
        
        if style == 'thought':
            # Draw cloud-like thought bubble
            self._draw_thought_bubble(draw, x, y, w, h, bubble_style)
        elif style == 'shout':
            # Draw jagged explosion-style bubble
            self._draw_shout_bubble(draw, x, y, w, h, bubble_style)
        else:
            # Draw regular speech bubble
            self._draw_speech_bubble(draw, x, y, w, h, bubble_style, tail_position)
        
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    
    def _draw_speech_bubble(self, draw, x, y, w, h, style, tail_pos):
        """Draw a standard speech bubble with optional tail."""
        # Main bubble (rounded rectangle)
        bbox = [x - w//2, y - h//2, x + w//2, y + h//2]
        draw.rounded_rectangle(bbox, radius=20, fill=style['color'], outline=style['border'], width=3)
        
        # Add tail if specified
        if tail_pos and style.get('tail', True):
            # Calculate tail points
            tail_base_x = x
            tail_base_y = y + h//2
            
            # Create tail triangle
            tail_points = [
                (tail_base_x - 15, tail_base_y),
                (tail_base_x + 15, tail_base_y),
                tail_pos
            ]
            draw.polygon(tail_points, fill=style['color'], outline=style['border'])
    
    def _draw_thought_bubble(self, draw, x, y, w, h, style):
        """Draw a cloud-like thought bubble."""
        # Draw multiple overlapping circles to create cloud effect
        circles = [
            (x - w//3, y, 25),
            (x - w//6, y - h//3, 20),
            (x + w//6, y - h//3, 20),
            (x + w//3, y, 25),
            (x + w//4, y + h//4, 18),
            (x - w//4, y + h//4, 18),
            (x, y - h//4, 30),
            (x, y + h//6, 28),
        ]
        
        # Draw cloud puffs
        for cx, cy, radius in circles:
            draw.ellipse([cx-radius, cy-radius, cx+radius, cy+radius], 
                        fill=style['color'], outline=style['border'], width=2)
        
        # Draw small bubbles leading to thought
        for i in range(3):
            bx = x - w//2 - 20 - i*15
            by = y + h//2 + 10 + i*15
            r = 8 - i*2
            draw.ellipse([bx-r, by-r, bx+r, by+r], 
                        fill=style['color'], outline=style['border'], width=2)
    
    def _draw_shout_bubble(self, draw, x, y, w, h, style):
        """Draw a jagged explosion-style shout bubble."""
        # Create star-burst shape
        points = []
        num_points = 16
        for i in range(num_points):
            angle = (2 * math.pi * i) / num_points
            if i % 2 == 0:
                # Outer points
                radius = max(w, h) // 2
            else:
                # Inner points
                radius = max(w, h) // 3
            
            px = x + radius * math.cos(angle)
            py = y + radius * math.sin(angle)
            points.append((px, py))
        
        draw.polygon(points, fill=style['color'], outline=style['border'], width=3)
    
    def add_action_lines(
        self,
        image: np.ndarray,
        center: Tuple[int, int],
        style: str = 'speed',
        intensity: float = 1.0,
        color: Tuple[int, int, int] = (255, 255, 255)
    ) -> np.ndarray:
        """
        Add action lines to convey motion.
        
        Args:
            image: Input image
            center: (x, y) center point of action
            style: 'speed', 'impact', 'zoom', 'motion'
            intensity: Strength of effect (0.0 to 1.0)
            color: Line color
        """
        overlay = image.copy()
        h, w = image.shape[:2]
        
        if style == 'speed':
            # Horizontal speed lines
            num_lines = int(20 * intensity)
            for i in range(num_lines):
                y_pos = np.random.randint(0, h)
                x_start = 0
                x_end = np.random.randint(w//4, w//2)
                thickness = np.random.randint(1, 3)
                cv2.line(overlay, (x_start, y_pos), (x_end, y_pos), color, thickness)
                
        elif style == 'impact':
            # Radial impact lines
            num_lines = int(30 * intensity)
            for i in range(num_lines):
                angle = (2 * np.pi * i) / num_lines
                # Random variation in line length
                length = np.random.randint(50, 150) * intensity
                
                end_x = int(center[0] + length * np.cos(angle))
                end_y = int(center[1] + length * np.sin(angle))
                
                start_x = int(center[0] + 20 * np.cos(angle))
                start_y = int(center[1] + 20 * np.sin(angle))
                
                cv2.line(overlay, (start_x, start_y), (end_x, end_y), color, 2)
                
        elif style == 'zoom':
            # Zoom/focus lines pointing to center
            num_lines = int(16 * intensity)
            for i in range(num_lines):
                angle = (2 * np.pi * i) / num_lines
                
                # Lines from edges toward center
                if abs(np.cos(angle)) > abs(np.sin(angle)):
                    # Vertical edges
                    if np.cos(angle) > 0:
                        start_x = w - 1
                    else:
                        start_x = 0
                    start_y = int(center[1] + (start_x - center[0]) * np.tan(angle))
                else:
                    # Horizontal edges
                    if np.sin(angle) > 0:
                        start_y = h - 1
                    else:
                        start_y = 0
                    start_x = int(center[0] + (start_y - center[1]) / np.tan(angle))
                
                # Don't draw all the way to center
                end_x = int(center[0] + (start_x - center[0]) * 0.3)
                end_y = int(center[1] + (start_y - center[1]) * 0.3)
                
                if 0 <= start_x < w and 0 <= start_y < h:
                    cv2.line(overlay, (start_x, start_y), (end_x, end_y), color, 2)
                    
        elif style == 'motion':
            # Motion blur lines following movement
            num_lines = int(15 * intensity)
            for i in range(num_lines):
                offset_y = np.random.randint(-30, 30)
                offset_x = np.random.randint(-10, 10)
                
                start_x = center[0] + offset_x
                start_y = center[1] + offset_y
                end_x = start_x - int(100 * intensity)
                end_y = start_y + np.random.randint(-5, 5)
                
                if 0 <= start_x < w and 0 <= start_y < h:
                    cv2.line(overlay, (start_x, start_y), (end_x, end_y), color, 1)
        
        # Blend overlay with original
        alpha = 0.7
        result = cv2.addWeighted(image, 1-alpha, overlay, alpha, 0)
        return result
    
    def apply_halftone_effect(
        self,
        image: np.ndarray,
        dot_size: int = 4,
        style: str = 'classic'
    ) -> np.ndarray:
        """
        Apply halftone/Ben Day dot effect for comic book printing style.
        
        Args:
            image: Input image
            dot_size: Size of halftone dots
            style: 'classic', 'color', 'newspaper'
        """
        h, w = image.shape[:2]
        
        if style == 'classic':
            # Convert to grayscale for classic halftone
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Create halftone pattern
            result = np.ones_like(gray) * 255
            
            for y in range(0, h, dot_size * 2):
                for x in range(0, w, dot_size * 2):
                    # Get average intensity in this region
                    region = gray[y:y+dot_size*2, x:x+dot_size*2]
                    if region.size > 0:
                        intensity = np.mean(region) / 255.0
                        
                        # Draw dot proportional to darkness
                        radius = int((1 - intensity) * dot_size)
                        if radius > 0:
                            cv2.circle(result, (x + dot_size, y + dot_size), 
                                     radius, 0, -1)
            
            # Convert back to BGR
            result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
            
        elif style == 'color':
            # Separate color channels for CMYK-style halftone
            result = np.ones_like(image) * 255
            
            # Process each channel with different angles
            angles = [15, 75, 0]  # Different screen angles for each channel
            
            for c, angle in enumerate(angles):
                channel = image[:, :, c]
                
                # Create rotated grid for this channel
                for y in range(0, h, dot_size * 2):
                    for x in range(0, w, dot_size * 2):
                        # Apply rotation offset
                        offset_x = int(dot_size * np.sin(np.radians(angle)))
                        offset_y = int(dot_size * np.cos(np.radians(angle)))
                        
                        px = x + (y // (dot_size * 2)) * offset_x
                        py = y + (x // (dot_size * 2)) * offset_y
                        
                        if 0 <= px < w and 0 <= py < h:
                            region = channel[max(0,py):min(h,py+dot_size*2), 
                                           max(0,px):min(w,px+dot_size*2)]
                            if region.size > 0:
                                intensity = np.mean(region) / 255.0
                                radius = int(intensity * dot_size)
                                if radius > 0:
                                    color = [0, 0, 0]
                                    color[c] = 255
                                    cv2.circle(result, (px + dot_size, py + dot_size),
                                             radius, color, -1)
            
        elif style == 'newspaper':
            # High contrast black and white newspaper print style
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Apply threshold for high contrast
            _, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)
            
            # Add noise for authentic newspaper texture
            noise = np.random.randint(0, 50, (h, w), dtype=np.uint8)
            binary = cv2.add(binary, noise)
            
            # Create dot pattern
            result = np.ones_like(gray) * 245  # Slightly off-white
            
            for y in range(0, h, dot_size):
                for x in range(0, w, dot_size):
                    if binary[y, x] < 128:
                        cv2.rectangle(result, (x, y), (x+dot_size-1, y+dot_size-1), 0, -1)
            
            result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
        
        return result
    
    def create_dramatic_panel_mask(
        self,
        width: int,
        height: int,
        style: str = 'diagonal',
        position: str = 'top_left'
    ) -> np.ndarray:
        """
        Create dramatic panel shapes for dynamic layouts.
        
        Args:
            width: Panel width
            height: Panel height
            style: 'diagonal', 'jagged', 'curved', 'explosion'
            position: Position context for the panel
            
        Returns:
            Binary mask for panel shape
        """
        mask = np.zeros((height, width), dtype=np.uint8)
        
        if style == 'diagonal':
            # Diagonal cut panel
            points = np.array([
                [0, 0],
                [width, 0],
                [width, int(height * 0.7)],
                [0, height]
            ], dtype=np.int32)
            cv2.fillPoly(mask, [points], 255)
            
        elif style == 'jagged':
            # Jagged edge panel (action scene)
            points = [[0, 0]]
            
            # Top edge - jagged
            for i in range(5):
                x = int(width * (i + 1) / 5)
                y = np.random.randint(0, 30)
                points.append([x, y])
            
            # Right edge - straight
            points.append([width, height])
            
            # Bottom edge - jagged
            for i in range(5, 0, -1):
                x = int(width * i / 5)
                y = height - np.random.randint(0, 30)
                points.append([x, y])
            
            # Left edge
            points.append([0, height])
            
            points_array = np.array(points, dtype=np.int32)
            cv2.fillPoly(mask, [points_array], 255)
            
        elif style == 'curved':
            # Curved/circular panel
            center = (width // 2, height // 2)
            radius = min(width, height) // 2 - 10
            cv2.circle(mask, center, radius, 255, -1)
            
        elif style == 'explosion':
            # Explosion/starburst shape
            center = (width // 2, height // 2)
            points = []
            num_points = 12
            
            for i in range(num_points):
                angle = (2 * np.pi * i) / num_points
                if i % 2 == 0:
                    radius = min(width, height) // 2
                else:
                    radius = min(width, height) // 3
                
                x = int(center[0] + radius * np.cos(angle))
                y = int(center[1] + radius * np.sin(angle))
                points.append([x, y])
            
            points_array = np.array(points, dtype=np.int32)
            cv2.fillPoly(mask, [points_array], 255)
        
        else:
            # Default rectangular panel
            mask[:] = 255
        
        return mask
    
    def detect_action_scene(self, image: np.ndarray) -> Dict[str, float]:
        """
        Analyze image to detect if it's an action scene.
        
        Returns:
            Dictionary with motion score, contrast score, etc.
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Calculate motion blur (high frequency content indicates less motion)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        motion_score = max(0, 1 - (laplacian_var / 1000))  # Normalize
        
        # Calculate contrast (high contrast often in action scenes)
        contrast = gray.std()
        contrast_score = min(1, contrast / 80)
        
        # Edge density (action scenes have more edges)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        return {
            'motion_score': motion_score,
            'contrast_score': contrast_score,
            'edge_density': edge_density,
            'is_action': (motion_score > 0.5 or edge_density > 0.1)
        }