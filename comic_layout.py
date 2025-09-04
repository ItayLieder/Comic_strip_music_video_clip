"""
Comic layout module for creating comic book style layouts from extracted video frames.
Arranges 16 images in various comic panel layouts.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from PIL import Image, ImageDraw


class ComicLayoutCreator:
    """Creates comic book style layouts from a set of images."""
    
    def __init__(
        self,
        page_width: int = 2480,  # A4 at 300 DPI
        page_height: int = 3508,  # A4 at 300 DPI
        panel_padding: int = 3,   # Minimal space between panels
        page_margin: int = 10,   # Minimal page margin
        background_color: Tuple[int, int, int] = (255, 255, 255),
        border_width: int = 3,
        border_color: Tuple[int, int, int] = (0, 0, 0)
    ):
        """
        Initialize the comic layout creator.
        
        Args:
            page_width: Width of the comic page in pixels
            page_height: Height of the comic page in pixels
            panel_padding: Space between panels in pixels
            page_margin: Margin around the entire page in pixels
            background_color: RGB background color
            border_width: Width of panel borders in pixels
            border_color: RGB color of panel borders
        """
        self.page_width = page_width
        self.page_height = page_height
        self.panel_padding = panel_padding
        self.page_margin = page_margin
        self.background_color = background_color
        self.border_width = border_width
        self.border_color = border_color
        
        # Calculate available space for panels
        self.content_width = page_width - (2 * page_margin)
        self.content_height = page_height - (2 * page_margin)
    
    def create_page(self, image_paths: List[Path], layout: str = "grid_4x4") -> np.ndarray:
        """
        Create a comic page from a list of image paths.
        
        Args:
            image_paths: List of paths to images (expects 16 images)
            layout: Layout style ('grid_4x4', 'varied', 'storyboard')
            
        Returns:
            Comic page as numpy array
        """
        # Load and validate images
        images = self._load_images(image_paths[:16])  # Take first 16 images
        
        if len(images) < 16:
            print(f"Warning: Only {len(images)} images loaded, padding with blank panels")
            # Pad with blank panels if needed
            while len(images) < 16:
                blank = np.full((200, 300, 3), self.background_color, dtype=np.uint8)
                images.append(blank)
        
        # Create the layout based on the specified style
        if layout == "grid_4x4":
            return self._create_grid_layout(images)
        elif layout == "varied":
            return self._create_varied_layout(images)
        elif layout == "storyboard":
            return self._create_storyboard_layout(images)
        else:
            return self._create_grid_layout(images)  # Default to grid
    
    def _load_images(self, image_paths: List[Path]) -> List[np.ndarray]:
        """Load images from file paths."""
        images = []
        
        for path in image_paths:
            try:
                img = cv2.imread(str(path))
                if img is not None:
                    # Convert BGR to RGB
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    images.append(img)
                    print(f"Loaded: {path.name}")
                else:
                    print(f"Warning: Could not load {path.name}")
            except Exception as e:
                print(f"Error loading {path.name}: {e}")
        
        return images
    
    def _create_grid_layout(self, images: List[np.ndarray]) -> np.ndarray:
        """Create a 4x4 grid layout."""
        # Calculate panel dimensions with minimal padding
        panel_width = (self.content_width - 3 * self.panel_padding) // 4
        panel_height = (self.content_height - 3 * self.panel_padding) // 4
        
        # Debug: print actual dimensions
        print(f"Grid layout: {panel_width}x{panel_height} per panel, padding: {self.panel_padding}px")
        print(f"Content area: {self.content_width}x{self.content_height}")
        
        # Create the page
        page = np.full((self.page_height, self.page_width, 3), self.background_color, dtype=np.uint8)
        
        # Place images in 4x4 grid
        for i, img in enumerate(images):
            row = i // 4
            col = i % 4
            
            # Calculate position
            x = self.page_margin + col * (panel_width + self.panel_padding)
            y = self.page_margin + row * (panel_height + self.panel_padding)
            
            # Resize image to fit panel
            resized_img = self._resize_image_to_fit(img, panel_width, panel_height)
            
            # Center the image in the panel
            img_h, img_w = resized_img.shape[:2]
            center_x = x + (panel_width - img_w) // 2
            center_y = y + (panel_height - img_h) // 2
            
            # Place image
            page[center_y:center_y + img_h, center_x:center_x + img_w] = resized_img
            
            # Add border
            if self.border_width > 0:
                self._add_border(page, center_x, center_y, img_w, img_h)
        
        return page
    
    def _create_varied_layout(self, images: List[np.ndarray]) -> np.ndarray:
        """Create a varied comic book layout with different panel sizes."""
        page = np.full((self.page_height, self.page_width, 3), self.background_color, dtype=np.uint8)
        
        # Define a varied layout pattern
        # Large panel at top, smaller panels below
        layouts = [
            # (x_ratio, y_ratio, width_ratio, height_ratio) relative to content area
            (0.0, 0.0, 1.0, 0.3),  # Large top panel (images 0-1)
            (0.0, 0.35, 0.5, 0.25),  # Medium left (images 2-3)
            (0.55, 0.35, 0.45, 0.25),  # Medium right (images 4-5)
            (0.0, 0.65, 0.25, 0.35),  # Small bottom left (images 6-7)
            (0.3, 0.65, 0.25, 0.35),  # Small bottom center (images 8-9)
            (0.6, 0.65, 0.4, 0.35),   # Medium bottom right (images 10-15)
        ]
        
        # Map images to layout sections
        image_groups = [
            images[0:2],   # Top large panel
            images[2:4],   # Medium left
            images[4:6],   # Medium right  
            images[6:8],   # Small bottom left
            images[8:10],  # Small bottom center
            images[10:16]  # Bottom right section
        ]
        
        for layout_idx, (x_ratio, y_ratio, w_ratio, h_ratio) in enumerate(layouts):
            if layout_idx >= len(image_groups):
                break
                
            section_images = image_groups[layout_idx]
            
            # Calculate section dimensions
            section_w = int(self.content_width * w_ratio)
            section_h = int(self.content_height * h_ratio)
            section_x = self.page_margin + int(self.content_width * x_ratio)
            section_y = self.page_margin + int(self.content_height * y_ratio)
            
            # Arrange images within this section
            if len(section_images) == 1:
                self._place_single_image(page, section_images[0], section_x, section_y, section_w, section_h)
            else:
                self._place_image_grid(page, section_images, section_x, section_y, section_w, section_h)
        
        return page
    
    def _create_storyboard_layout(self, images: List[np.ndarray]) -> np.ndarray:
        """Create a cinematic storyboard layout."""
        page = np.full((self.page_height, self.page_width, 3), self.background_color, dtype=np.uint8)
        
        # Create 2 columns, 8 rows for cinematic aspect
        panel_width = (self.content_width - self.panel_padding) // 2
        panel_height = (self.content_height - 7 * self.panel_padding) // 8
        
        for i, img in enumerate(images):
            if i >= 16:
                break
                
            row = i // 2
            col = i % 2
            
            x = self.page_margin + col * (panel_width + self.panel_padding)
            y = self.page_margin + row * (panel_height + self.panel_padding)
            
            # Resize to fit panel with letterboxing for cinematic effect
            resized_img = self._resize_image_to_fit(img, panel_width, panel_height, maintain_aspect=True)
            
            # Center the image
            img_h, img_w = resized_img.shape[:2]
            center_x = x + (panel_width - img_w) // 2
            center_y = y + (panel_height - img_h) // 2
            
            # Place image
            page[center_y:center_y + img_h, center_x:center_x + img_w] = resized_img
            
            # Add border
            if self.border_width > 0:
                self._add_border(page, center_x, center_y, img_w, img_h)
        
        return page
    
    def _place_single_image(self, page: np.ndarray, image: np.ndarray, x: int, y: int, w: int, h: int):
        """Place a single image in the specified area."""
        resized_img = self._resize_image_to_fit(image, w, h)
        img_h, img_w = resized_img.shape[:2]
        
        center_x = x + (w - img_w) // 2
        center_y = y + (h - img_h) // 2
        
        page[center_y:center_y + img_h, center_x:center_x + img_w] = resized_img
        
        if self.border_width > 0:
            self._add_border(page, center_x, center_y, img_w, img_h)
    
    def _place_image_grid(self, page: np.ndarray, images: List[np.ndarray], x: int, y: int, w: int, h: int):
        """Place multiple images in a grid within the specified area."""
        num_images = len(images)
        if num_images == 2:
            # 1x2 or 2x1 grid
            cols = 2
            rows = 1
        elif num_images <= 4:
            # 2x2 grid
            cols = 2
            rows = 2
        else:
            # 3x2 grid for 6 images
            cols = 3
            rows = 2
        
        panel_w = (w - (cols - 1) * self.panel_padding) // cols
        panel_h = (h - (rows - 1) * self.panel_padding) // rows
        
        for i, img in enumerate(images[:cols * rows]):
            row = i // cols
            col = i % cols
            
            panel_x = x + col * (panel_w + self.panel_padding)
            panel_y = y + row * (panel_h + self.panel_padding)
            
            self._place_single_image(page, img, panel_x, panel_y, panel_w, panel_h)
    
    def _resize_image_to_fit(
        self, 
        image: np.ndarray, 
        target_width: int, 
        target_height: int,
        maintain_aspect: bool = True
    ) -> np.ndarray:
        """Resize image to fit within target dimensions."""
        if not maintain_aspect:
            return cv2.resize(image, (target_width, target_height))
        
        h, w = image.shape[:2]
        
        # Calculate scaling factor to fit within target dimensions
        scale_w = target_width / w
        scale_h = target_height / h
        scale = min(scale_w, scale_h)
        
        # Calculate new dimensions
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Resize image
        return cv2.resize(image, (new_w, new_h))
    
    def _add_border(self, page: np.ndarray, x: int, y: int, width: int, height: int):
        """Add a border around an image panel."""
        # Draw border rectangle
        border_thickness = self.border_width
        
        # Top and bottom borders
        page[y:y + border_thickness, x:x + width] = self.border_color
        page[y + height - border_thickness:y + height, x:x + width] = self.border_color
        
        # Left and right borders
        page[y:y + height, x:x + border_thickness] = self.border_color
        page[y:y + height, x + width - border_thickness:x + width] = self.border_color
    
    def save_page(self, page: np.ndarray, output_path: str):
        """Save the comic page to a file."""
        # Convert RGB to BGR for OpenCV
        page_bgr = cv2.cvtColor(page, cv2.COLOR_RGB2BGR)
        
        # Ensure we have a full path
        full_path = Path(output_path).resolve()
        
        # Create parent directory if it doesn't exist
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"Saving to: {full_path}")
        success = cv2.imwrite(str(full_path), page_bgr)
        
        if success:
            print(f"✓ Comic page saved to: {full_path}")
        else:
            print(f"✗ Failed to save comic page to: {full_path}")
            # Try alternative save method using PIL
            from PIL import Image
            pil_image = Image.fromarray(page)  # page is already RGB
            pil_image.save(str(full_path))
            print(f"✓ Saved using PIL instead")


def create_comic_page(
    frames_dir: str,
    output_path: str,
    page_width: int = 2480,
    page_height: int = 3508,
    layout: str = "grid_4x4"
) -> str:
    """
    Convenience function to create a comic page from a directory of frames.
    
    Args:
        frames_dir: Directory containing frame images
        output_path: Path to save the comic page
        page_width: Width of the output page
        page_height: Height of the output page
        layout: Layout style ('grid_4x4', 'varied', 'storyboard')
        
    Returns:
        Path to the created comic page
    """
    frames_path = Path(frames_dir)
    frame_files = sorted(frames_path.glob("*.png"))
    
    if len(frame_files) < 16:
        print(f"Warning: Only found {len(frame_files)} frames, need 16")
    
    creator = ComicLayoutCreator(page_width=page_width, page_height=page_height)
    page = creator.create_page(frame_files, layout=layout)
    creator.save_page(page, output_path)
    
    return output_path