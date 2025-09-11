"""
Gutter effects module for adding depth and shadows between comic panels.
Creates gradient shadows and depth effects in the spaces between panels.
"""

import cv2
import numpy as np
from typing import Tuple, List


class GutterEffects:
    """Creates gradient shadow effects in panel gutters."""
    
    def __init__(self):
        """Initialize gutter effects."""
        self.shadow_colors = {
            'subtle': (220, 220, 220),      # Light gray
            'medium': (180, 180, 180),      # Medium gray
            'dark': (120, 120, 120),        # Dark gray
            'dramatic': (80, 80, 80),       # Very dark gray
        }
    
    def add_horizontal_gutter_shadow(
        self, 
        image: np.ndarray,
        y_start: int,
        y_end: int,
        x_start: int = 0,
        x_end: int = None,
        intensity: str = 'medium',
        gradient_size: int = 15
    ) -> None:
        """
        Add horizontal gradient shadow in a gutter.
        
        Args:
            image: The page image to modify
            y_start: Top of gutter
            y_end: Bottom of gutter
            x_start: Left edge (default: 0)
            x_end: Right edge (default: image width)
            intensity: Shadow intensity ('subtle', 'medium', 'dark', 'dramatic')
            gradient_size: Size of gradient fade in pixels
        """
        if x_end is None:
            x_end = image.shape[1]
        
        gutter_height = y_end - y_start
        if gutter_height <= 0:
            return
        
        shadow_color = self.shadow_colors.get(intensity, self.shadow_colors['medium'])
        
        # Create gradient from top and bottom edges
        for i in range(gutter_height):
            y = y_start + i
            
            # Calculate distance from edges
            dist_from_top = min(i, gradient_size)
            dist_from_bottom = min(gutter_height - i - 1, gradient_size)
            
            # Use minimum distance (creates shadow from both edges)
            edge_distance = min(dist_from_top, dist_from_bottom)
            
            # Calculate alpha based on distance
            if edge_distance < gradient_size:
                alpha = 1.0 - (edge_distance / gradient_size)
                alpha = alpha * 0.3  # Max shadow opacity
                
                # Blend shadow color with existing pixels
                current_color = image[y, x_start:x_end].astype(np.float32)
                shadow_overlay = np.full_like(current_color, shadow_color, dtype=np.float32)
                
                blended = current_color * (1 - alpha) + shadow_overlay * alpha
                image[y, x_start:x_end] = blended.astype(np.uint8)
    
    def add_vertical_gutter_shadow(
        self,
        image: np.ndarray,
        x_start: int,
        x_end: int,
        y_start: int = 0,
        y_end: int = None,
        intensity: str = 'medium',
        gradient_size: int = 15
    ) -> None:
        """
        Add vertical gradient shadow in a gutter.
        
        Args:
            image: The page image to modify
            x_start: Left edge of gutter
            x_end: Right edge of gutter
            y_start: Top edge (default: 0)
            y_end: Bottom edge (default: image height)
            intensity: Shadow intensity
            gradient_size: Size of gradient fade in pixels
        """
        if y_end is None:
            y_end = image.shape[0]
        
        gutter_width = x_end - x_start
        if gutter_width <= 0:
            return
        
        shadow_color = self.shadow_colors.get(intensity, self.shadow_colors['medium'])
        
        # Create gradient from left and right edges
        for i in range(gutter_width):
            x = x_start + i
            
            # Calculate distance from edges
            dist_from_left = min(i, gradient_size)
            dist_from_right = min(gutter_width - i - 1, gradient_size)
            
            # Use minimum distance (creates shadow from both edges)
            edge_distance = min(dist_from_left, dist_from_right)
            
            # Calculate alpha based on distance
            if edge_distance < gradient_size:
                alpha = 1.0 - (edge_distance / gradient_size)
                alpha = alpha * 0.3  # Max shadow opacity
                
                # Blend shadow color with existing pixels
                current_color = image[y_start:y_end, x].astype(np.float32)
                shadow_overlay = np.full_like(current_color, shadow_color, dtype=np.float32)
                
                blended = current_color * (1 - alpha) + shadow_overlay * alpha
                image[y_start:y_end, x] = blended.astype(np.uint8)
    
    def add_panel_drop_shadow(
        self,
        image: np.ndarray,
        panel_x: int,
        panel_y: int,
        panel_width: int,
        panel_height: int,
        offset_x: int = 3,
        offset_y: int = 3,
        blur_size: int = 8,
        opacity: float = 0.4
    ) -> None:
        """
        Add drop shadow to a specific panel.
        
        Args:
            image: The page image to modify
            panel_x, panel_y: Top-left corner of panel
            panel_width, panel_height: Panel dimensions
            offset_x, offset_y: Shadow offset
            blur_size: Size of shadow blur
            opacity: Shadow opacity (0.0 to 1.0)
        """
        # Create shadow mask
        shadow_mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
        
        # Shadow position
        shadow_x = panel_x + offset_x
        shadow_y = panel_y + offset_y
        
        # Draw shadow rectangle
        cv2.rectangle(shadow_mask, 
                     (shadow_x, shadow_y), 
                     (shadow_x + panel_width, shadow_y + panel_height), 
                     255, -1)
        
        # Blur the shadow
        if blur_size > 0:
            shadow_mask = cv2.GaussianBlur(shadow_mask, (blur_size * 2 + 1, blur_size * 2 + 1), 0)
        
        # Apply shadow to image
        shadow_alpha = shadow_mask.astype(np.float32) / 255.0 * opacity
        
        for c in range(3):  # For each color channel
            image[:, :, c] = (image[:, :, c].astype(np.float32) * (1 - shadow_alpha) + 
                             80 * shadow_alpha).astype(np.uint8)  # Dark gray shadow
    
    def add_grid_gutter_shadows(
        self,
        image: np.ndarray,
        grid_rows: int,
        grid_cols: int,
        panel_width: int,
        panel_height: int,
        panel_padding: int,
        start_x: int,
        start_y: int,
        intensity: str = 'medium'
    ) -> None:
        """
        Add gradient shadows to all gutters in a grid layout.
        
        Args:
            image: The page image to modify
            grid_rows, grid_cols: Grid dimensions
            panel_width, panel_height: Individual panel dimensions
            panel_padding: Space between panels
            start_x, start_y: Grid starting position
            intensity: Shadow intensity
        """
        gradient_size = max(3, panel_padding // 2)
        
        # Horizontal gutters (between rows)
        for row in range(grid_rows - 1):
            gutter_y_start = start_y + (row + 1) * panel_height + row * panel_padding
            gutter_y_end = gutter_y_start + panel_padding
            
            self.add_horizontal_gutter_shadow(
                image,
                gutter_y_start,
                gutter_y_end,
                start_x,
                start_x + grid_cols * panel_width + (grid_cols - 1) * panel_padding,
                intensity,
                gradient_size
            )
        
        # Vertical gutters (between columns)
        for col in range(grid_cols - 1):
            gutter_x_start = start_x + (col + 1) * panel_width + col * panel_padding
            gutter_x_end = gutter_x_start + panel_padding
            
            self.add_vertical_gutter_shadow(
                image,
                gutter_x_start,
                gutter_x_end,
                start_y,
                start_y + grid_rows * panel_height + (grid_rows - 1) * panel_padding,
                intensity,
                gradient_size
            )
    
    def add_depth_enhancement(
        self,
        image: np.ndarray,
        panel_positions: List[Tuple[int, int, int, int]],
        intensity: str = 'subtle'
    ) -> None:
        """
        Add subtle depth enhancement around all panels.
        
        Args:
            image: The page image to modify
            panel_positions: List of (x, y, width, height) tuples for each panel
            intensity: Effect intensity
        """
        for x, y, width, height in panel_positions:
            # Add very subtle drop shadow
            self.add_panel_drop_shadow(
                image, x, y, width, height,
                offset_x=2, offset_y=2, blur_size=4, opacity=0.15
            )
    
    def add_bleeding_panel_shadow(
        self,
        image: np.ndarray,
        panel_x: int,
        panel_y: int,
        panel_width: int,
        panel_height: int
    ) -> None:
        """
        Add special shadow effect for bleeding panels to enhance the "pop-out" effect.
        
        Args:
            image: The page image to modify
            panel_x, panel_y: Panel position
            panel_width, panel_height: Panel dimensions
        """
        # Add stronger drop shadow for bleeding panels
        self.add_panel_drop_shadow(
            image, panel_x, panel_y, panel_width, panel_height,
            offset_x=6, offset_y=6, blur_size=12, opacity=0.6
        )