"""
Comic book filter effects for transforming images into cartoon/comic style.
Includes edge detection, color quantization, and stylization filters.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


class ComicFilters:
    """Applies comic book style filters to images."""
    
    def __init__(self):
        """Initialize comic filters."""
        self.edge_methods = ['canny', 'adaptive', 'laplacian', 'sobel']
        
    def apply_cartoon_filter(
        self, 
        image: np.ndarray,
        num_colors: int = 8,
        blur_kernel: int = 7,
        edge_thickness: int = 2,
        edge_threshold: Tuple[int, int] = (50, 100)
    ) -> np.ndarray:
        """
        Apply cartoon/comic book filter to an image.
        
        Args:
            image: Input image (BGR)
            num_colors: Number of colors to quantize to
            blur_kernel: Blur kernel size for smoothing
            edge_thickness: Thickness of edge lines
            edge_threshold: Canny edge detection thresholds
            
        Returns:
            Cartoon-styled image
        """
        # 1. Smooth the image
        smooth = cv2.bilateralFilter(image, blur_kernel, 80, 80)
        
        # 2. Create edge mask
        gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, edge_threshold[0], edge_threshold[1])
        
        # Dilate edges to make them thicker
        kernel = np.ones((edge_thickness, edge_thickness), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)
        
        # 3. Quantize colors (reduce color palette)
        quantized = self._quantize_colors(smooth, num_colors)
        
        # 4. Combine edges with quantized image
        # Convert edges to 3-channel
        edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        
        # Apply edges as dark lines
        result = np.where(edges_colored == 255, 0, quantized)
        
        return result.astype(np.uint8)
    
    def apply_cel_shading(
        self,
        image: np.ndarray,
        num_shades: int = 4,
        blur_amount: int = 3
    ) -> np.ndarray:
        """
        Apply cel-shading effect (flat shading like animation).
        
        Args:
            image: Input image
            num_shades: Number of shading levels per channel
            blur_amount: Initial blur for smoothing
            
        Returns:
            Cel-shaded image
        """
        # Smooth the image
        if blur_amount > 0:
            smooth = cv2.GaussianBlur(image, (blur_amount*2+1, blur_amount*2+1), 0)
        else:
            smooth = image.copy()
        
        # Convert to float for processing
        smooth_float = smooth.astype(np.float32) / 255.0
        
        # Quantize each channel
        for c in range(3):
            channel = smooth_float[:, :, c]
            # Create discrete shading levels
            quantized = np.floor(channel * num_shades) / num_shades
            smooth_float[:, :, c] = quantized
        
        # Convert back to uint8
        result = (smooth_float * 255).astype(np.uint8)
        
        return result
    
    def apply_posterize_effect(
        self,
        image: np.ndarray,
        levels: int = 6
    ) -> np.ndarray:
        """
        Apply posterization effect (reduce tonal levels).
        
        Args:
            image: Input image
            levels: Number of tonal levels per channel
            
        Returns:
            Posterized image
        """
        # Calculate step size
        step = 256 // levels
        
        # Apply posterization
        result = image.copy()
        result = (result // step) * step
        
        return result
    
    def apply_comic_ink_effect(
        self,
        image: np.ndarray,
        line_thickness: int = 3,
        blur_kernel: int = 5
    ) -> np.ndarray:
        """
        Apply comic ink effect with strong black outlines.
        
        Args:
            image: Input image
            line_thickness: Thickness of ink lines
            blur_kernel: Blur for base image
            
        Returns:
            Comic ink styled image
        """
        # Smooth base image
        base = cv2.GaussianBlur(image, (blur_kernel, blur_kernel), 0)
        
        # Create strong edge lines
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Use adaptive threshold for ink lines
        edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, 
                                     cv2.THRESH_BINARY, 9, 10)
        
        # Thicken lines
        kernel = np.ones((line_thickness, line_thickness), np.uint8)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # Convert edges to 3-channel and invert
        edges_colored = cv2.cvtColor(255 - edges, cv2.COLOR_GRAY2BGR)
        
        # Blend with base image
        result = cv2.multiply(base.astype(np.float32), edges_colored.astype(np.float32) / 255.0)
        
        return result.astype(np.uint8)
    
    def apply_vintage_comic_filter(
        self,
        image: np.ndarray,
        color_levels: int = 12,
        add_noise: bool = True,
        sepia_strength: float = 0.3
    ) -> np.ndarray:
        """
        Apply vintage comic book filter with limited colors and texture.
        
        Args:
            image: Input image
            color_levels: Number of color levels
            add_noise: Whether to add paper texture noise
            sepia_strength: Strength of sepia toning
            
        Returns:
            Vintage comic styled image
        """
        # Apply color quantization
        result = self._quantize_colors(image, color_levels)
        
        # Add slight sepia tone
        if sepia_strength > 0:
            result = self._apply_sepia(result, sepia_strength)
        
        # Add paper texture noise
        if add_noise:
            noise = np.random.normal(0, 10, result.shape).astype(np.int16)
            result = np.clip(result.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        return result
    
    def apply_pop_art_filter(
        self,
        image: np.ndarray,
        high_contrast: bool = True,
        saturate: float = 1.5
    ) -> np.ndarray:
        """
        Apply pop art style filter with high contrast and saturation.
        
        Args:
            image: Input image
            high_contrast: Whether to apply high contrast
            saturate: Saturation multiplier
            
        Returns:
            Pop art styled image
        """
        result = image.copy()
        
        # Increase saturation
        if saturate != 1.0:
            hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] = hsv[:, :, 1] * saturate
            hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
            result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        
        # Apply high contrast
        if high_contrast:
            result = cv2.convertScaleAbs(result, alpha=1.5, beta=-50)
        
        # Quantize colors
        result = self._quantize_colors(result, 8)
        
        return result
    
    def _quantize_colors(self, image: np.ndarray, num_colors: int) -> np.ndarray:
        """Reduce the number of colors in an image using k-means clustering."""
        # Reshape image to list of pixels
        data = image.reshape((-1, 3)).astype(np.float32)
        
        # Apply k-means clustering
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(data, num_colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        # Convert back to uint8 and reshape
        centers = np.uint8(centers)
        result = centers[labels.flatten()]
        result = result.reshape(image.shape)
        
        return result
    
    def _apply_sepia(self, image: np.ndarray, strength: float) -> np.ndarray:
        """Apply sepia tone effect."""
        # Sepia transformation matrix
        sepia_filter = np.array([
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189]
        ])
        
        # Apply sepia transformation
        sepia_img = cv2.transform(image, sepia_filter)
        sepia_img = np.clip(sepia_img, 0, 255)
        
        # Blend with original
        result = cv2.addWeighted(image.astype(np.float32), 1 - strength, 
                                sepia_img.astype(np.float32), strength, 0)
        
        return result.astype(np.uint8)
    
    def get_comic_filter_for_panel(self, panel_index: int, total_panels: int = 16) -> str:
        """
        Get a randomized comic filter for a panel to avoid spatial correlation.
        
        Args:
            panel_index: Panel index (0-based) - used as seed for consistency
            total_panels: Total number of panels
            
        Returns:
            Filter name to apply
        """
        import random
        
        # Use panel index as seed for consistent but random-looking distribution
        random.seed(panel_index * 7 + 42)  # Multiply by prime and add offset for better distribution
        
        # All available filters with equal probability
        filters = ['cartoon', 'cel_shading', 'pop_art', 'comic_ink', 'posterize', 'vintage']
        
        return random.choice(filters)
    
    def apply_filter_by_name(self, image: np.ndarray, filter_name: str, intensity: float = 0.4) -> np.ndarray:
        """Apply a subtle comic filter by name with intensity blending."""
        original = image.copy()
        
        if filter_name == 'cartoon':
            # Moderate cartoon effect
            filtered = self.apply_cartoon_filter(image, num_colors=14, edge_thickness=1)
        elif filter_name == 'cel_shading':
            # Moderate cel shading
            filtered = self.apply_cel_shading(image, num_shades=7, blur_amount=1)
        elif filter_name == 'pop_art':
            # Moderate pop art enhancement
            filtered = self.apply_pop_art_filter(image, high_contrast=False, saturate=1.2)
        elif filter_name == 'comic_ink':
            # Moderate ink effect
            filtered = self.apply_comic_ink_effect(image, line_thickness=1, blur_kernel=5)
        elif filter_name == 'posterize':
            # Moderate posterization
            filtered = self.apply_posterize_effect(image, levels=10)
        elif filter_name == 'vintage':
            # Moderate vintage look
            filtered = self.apply_vintage_comic_filter(image, color_levels=16, add_noise=False, sepia_strength=0.15)
        else:
            return image  # Return original if filter not recognized
        
        # Blend filtered image with original for subtlety
        result = cv2.addWeighted(original.astype(np.float32), 1 - intensity, 
                               filtered.astype(np.float32), intensity, 0)
        
        return result.astype(np.uint8)