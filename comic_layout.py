"""
Comic layout module for creating comic book style layouts from extracted video frames.
Arranges 16 images in various comic panel layouts with comic book effects.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from PIL import Image, ImageDraw
from color_grading import ColorGrading
from comic_filters import ComicFilters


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
        border_color: Tuple[int, int, int] = (0, 0, 0),
        crop_margins: Optional[Tuple[int, int, int, int]] = None,  # (left, right, top, bottom) margins to crop
        enable_effects: bool = True,  # Enable comic book effects
        hand_drawn_style: bool = True  # Add hand-drawn imperfections to panels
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
        self.crop_margins = crop_margins
        self.enable_effects = enable_effects
        self.hand_drawn_style = hand_drawn_style
        
        # Initialize color grading and comic filters
        self.color_grader = ColorGrading()
        self.comic_filters = ComicFilters()
        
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
                    # Keep in BGR format for comic filters - convert to RGB only at final save
                    
                    # Apply margin cropping if specified
                    if self.crop_margins:
                        left, right, top, bottom = self.crop_margins
                        h, w = img.shape[:2]
                        
                        # Validate crop boundaries
                        left = min(left, w - 1)
                        right = min(right, w)
                        top = min(top, h - 1) 
                        bottom = min(bottom, h)
                        
                        if left < right and top < bottom:
                            img = img[top:bottom, left:right]
                    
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
            
            # Apply hand-drawn imperfections
            actual_x, actual_y, actual_width, actual_height = self._apply_hand_drawn_imperfections(
                i, x, y, panel_width, panel_height)
            
            # Resize image to fit panel
            resized_img = self._resize_image_to_fit(img, actual_width, actual_height)
            
            # Apply moderate comic book filters based on panel position
            if self.enable_effects:
                filter_name = self.comic_filters.get_comic_filter_for_panel(i, 16)
                resized_img = self.comic_filters.apply_filter_by_name(resized_img, filter_name, intensity=0.5)
            
            # Center the image in the imperfected panel
            img_h, img_w = resized_img.shape[:2]
            center_x = actual_x + (actual_width - img_w) // 2
            center_y = actual_y + (actual_height - img_h) // 2
            
            # Place image
            page[center_y:center_y + img_h, center_x:center_x + img_w] = resized_img
            
            # Add hand-drawn border
            if self.border_width > 0:
                self._draw_hand_drawn_border(page, actual_x, actual_y, actual_width, actual_height, i)
        
        return page

    def _create_content_fitted_grid_layout(self, image_paths: List[Path]) -> np.ndarray:
        """Create a 4x4 grid layout with panel bleeding for dramatic moments."""
        # Load images
        images = self._load_images(image_paths[:16])
        
        if len(images) < 16:
            print(f"Warning: Only {len(images)} images loaded")
            while len(images) < 16:
                blank = np.full((200, 300, 3), self.background_color, dtype=np.uint8)
                images.append(blank)
        
        # Calculate average aspect ratio from all images
        aspect_ratios = []
        for img in images:
            img_h, img_w = img.shape[:2]
            aspect_ratios.append(img_w / img_h)
        avg_aspect = np.mean(aspect_ratios)
        
        print(f"Average image aspect ratio: {avg_aspect:.2f}")
        
        # Calculate optimal panel dimensions to minimize distortion
        # We have 4x4 grid, so we need to fit 4 panels horizontally and 4 vertically
        
        # Option 1: Fill width, adjust height to maintain aspect ratio
        panel_width_option1 = self.content_width // 4
        panel_height_option1 = int(panel_width_option1 / avg_aspect)
        total_height_option1 = panel_height_option1 * 4
        
        # Option 2: Fill height, adjust width to maintain aspect ratio  
        panel_height_option2 = self.content_height // 4
        panel_width_option2 = int(panel_height_option2 * avg_aspect)
        total_width_option2 = panel_width_option2 * 4
        
        # Choose the option that fits best within the page bounds
        if total_height_option1 <= self.content_height:
            # Option 1 fits - use full width
            panel_width = panel_width_option1
            panel_height = panel_height_option1
            print(f"Using width-optimized layout: {panel_width}x{panel_height} per panel")
        elif total_width_option2 <= self.content_width:
            # Option 2 fits - use full height
            panel_width = panel_width_option2
            panel_height = panel_height_option2
            print(f"Using height-optimized layout: {panel_width}x{panel_height} per panel")
        else:
            # Need to scale down to fit
            scale_w = self.content_width / (4 * avg_aspect * self.content_height / 4)
            scale_h = self.content_height / (4 * self.content_width / (4 * avg_aspect))
            
            if scale_w < scale_h:
                panel_width = self.content_width // 4
                panel_height = int(panel_width / avg_aspect)
            else:
                panel_height = self.content_height // 4
                panel_width = int(panel_height * avg_aspect)
            print(f"Using scaled layout to fit: {panel_width}x{panel_height} per panel")
        
        print(f"Content area: {self.content_width}x{self.content_height}")
        print(f"Grid dimensions: {panel_width*4}x{panel_height*4}")
        
        # Create the page
        page = np.full((self.page_height, self.page_width, 3), self.background_color, dtype=np.uint8)
        
        # Use minimal spacing between panels
        tight_panel_padding = 2  # Very small gap between panels
        
        # Calculate total grid size with minimal spacing
        total_panels_width = 4 * panel_width + 3 * tight_panel_padding
        total_panels_height = 4 * panel_height + 3 * tight_panel_padding
        
        # Center the grid on the page
        start_x = self.page_margin + (self.content_width - total_panels_width) // 2
        start_y = self.page_margin + (self.content_height - total_panels_height) // 2
        
        # Identify key panels for bleeding effect (climax moments)
        bleed_panels = [5, 9, 12, 15]  # More spread out for better effect
        bleed_amount = 60  # Much more dramatic bleeding
        
        # First pass: Draw non-bleeding panels
        for i, img in enumerate(images):
            if i in bleed_panels:
                continue  # Skip bleeding panels in first pass
            row = i // 4
            col = i % 4
            
            # Calculate base position with minimal spacing
            base_x = start_x + col * (panel_width + tight_panel_padding)
            base_y = start_y + row * (panel_height + tight_panel_padding)
            
            # Determine if this panel should bleed
            is_bleeding = i in bleed_panels
            
            # Adjust size and position for bleeding panels
            if is_bleeding:
                # Make panel larger and let it overflow
                actual_panel_width = panel_width + bleed_amount
                actual_panel_height = panel_height + bleed_amount
                x = base_x - bleed_amount // 2
                y = base_y - bleed_amount // 2
            else:
                actual_panel_width = panel_width
                actual_panel_height = panel_height
                x = base_x
                y = base_y
                
                # Apply hand-drawn imperfections for non-bleeding panels
                x, y, actual_panel_width, actual_panel_height = self._apply_hand_drawn_imperfections(
                    i, x, y, actual_panel_width, actual_panel_height)
            
            # Resize image to fit panel while maintaining aspect ratio
            img_h, img_w = img.shape[:2]
            img_aspect = img_w / img_h
            panel_aspect = actual_panel_width / actual_panel_height
            
            if img_aspect > panel_aspect:
                # Image is wider - fit to width
                new_width = actual_panel_width
                new_height = int(actual_panel_width / img_aspect)
            else:
                # Image is taller - fit to height
                new_height = actual_panel_height
                new_width = int(actual_panel_height * img_aspect)
            
            # Resize maintaining aspect ratio
            resized_img = cv2.resize(img, (new_width, new_height))
            
            # Apply moderate comic book filters based on panel position (filters expect BGR)
            if self.enable_effects:
                filter_name = self.comic_filters.get_comic_filter_for_panel(i, 16)
                resized_img = self.comic_filters.apply_filter_by_name(resized_img, filter_name, intensity=0.5)
            
            # Keep in BGR format - will convert page to RGB at final save
            
            # Center image in panel
            offset_x = (actual_panel_width - new_width) // 2
            offset_y = (actual_panel_height - new_height) // 2
            
            # Calculate actual placement position
            place_x = x + offset_x
            place_y = y + offset_y
            
            # Ensure we don't go out of bounds
            place_x = max(0, min(place_x, page.shape[1] - new_width))
            place_y = max(0, min(place_y, page.shape[0] - new_height))
            
            # Place image (bleeding panels will be placed on top of others)
            page[place_y:place_y + new_height, 
                 place_x:place_x + new_width] = resized_img
            
            # Add border (thicker for bleeding panels)
            if self.border_width > 0:
                if is_bleeding:
                    # Use regular rectangle for bleeding panels (keep them clean/dramatic)
                    cv2.rectangle(page, (place_x, place_y), 
                                (place_x + new_width, place_y + new_height), 
                                self.border_color, self.border_width + 2)
                else:
                    # Hand-drawn style border for normal panels
                    self._draw_hand_drawn_border(page, x, y, actual_panel_width, actual_panel_height, i)
        
        # Second pass: Draw bleeding panels (on top)
        for i, img in enumerate(images):
            if i not in bleed_panels:
                continue  # Only bleeding panels in second pass
                
            row = i // 4
            col = i % 4
            
            # Calculate base position with minimal spacing
            base_x = start_x + col * (panel_width + tight_panel_padding)
            base_y = start_y + row * (panel_height + tight_panel_padding)
            
            # Make panel larger and let it overflow
            actual_panel_width = panel_width + bleed_amount
            actual_panel_height = panel_height + bleed_amount
            x = base_x - bleed_amount // 2
            y = base_y - bleed_amount // 2
            
            # Resize image to fit panel while maintaining aspect ratio
            img_h, img_w = img.shape[:2]
            img_aspect = img_w / img_h
            panel_aspect = actual_panel_width / actual_panel_height
            
            if img_aspect > panel_aspect:
                new_width = actual_panel_width
                new_height = int(actual_panel_width / img_aspect)
            else:
                new_height = actual_panel_height
                new_width = int(actual_panel_height * img_aspect)
            
            # Resize maintaining aspect ratio
            resized_img = cv2.resize(img, (new_width, new_height))
            
            # Apply moderate comic book filters based on panel position (filters expect BGR)
            if self.enable_effects:
                filter_name = self.comic_filters.get_comic_filter_for_panel(i, 16)
                resized_img = self.comic_filters.apply_filter_by_name(resized_img, filter_name, intensity=0.5)
            
            # Keep in BGR format - will convert page to RGB at final save
            
            # Center image in panel
            offset_x = (actual_panel_width - new_width) // 2
            offset_y = (actual_panel_height - new_height) // 2
            
            # Calculate actual placement position
            place_x = x + offset_x
            place_y = y + offset_y
            
            # Ensure we don't go out of bounds
            place_x = max(0, min(place_x, page.shape[1] - new_width))
            place_y = max(0, min(place_y, page.shape[0] - new_height))
            
            # Place bleeding panel on top
            page[place_y:place_y + new_height, 
                 place_x:place_x + new_width] = resized_img
            
            # Add dramatic border for bleeding panels
            if self.border_width > 0:
                # First add a white border for contrast
                cv2.rectangle(page, (place_x - 2, place_y - 2), 
                            (place_x + new_width + 2, place_y + new_height + 2), 
                            (255, 255, 255), 4)
                # Then add thick black border
                cv2.rectangle(page, (place_x, place_y), 
                            (place_x + new_width, place_y + new_height), 
                            self.border_color, self.border_width + 4)
                
                # No shadow effects - removed for cleaner look
        
        return page

    def _analyze_layout_white_space(self, page: np.ndarray) -> Dict:
        """Analyze the generated layout to detect excessive white space between columns AND rows."""
        height, width = page.shape[:2]
        
        # Convert to grayscale for analysis
        if len(page.shape) == 3:
            gray = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)
        else:
            gray = page
        
        # Find non-white pixels (content)
        white_threshold = 240  # Consider pixels above this as white/background
        content_mask = gray < white_threshold
        
        # HORIZONTAL ANALYSIS (column gaps)
        column_content = np.sum(content_mask, axis=0)  # Sum of content pixels per column
        content_threshold_col = height * 0.1  # At least 10% of column height should have content
        content_columns = column_content > content_threshold_col
        
        # Find horizontal content regions (columns)
        h_content_regions = []
        in_content = False
        start = 0
        
        for i, has_content in enumerate(content_columns):
            if has_content and not in_content:
                start = i
                in_content = True
            elif not has_content and in_content:
                h_content_regions.append((start, i))
                in_content = False
        
        if in_content:
            h_content_regions.append((start, len(content_columns)))
        
        # Calculate horizontal gaps (between columns)
        h_gaps = []
        for i in range(len(h_content_regions) - 1):
            gap_start = h_content_regions[i][1]
            gap_end = h_content_regions[i + 1][0]
            gap_width = gap_end - gap_start
            h_gaps.append(gap_width)
        
        # VERTICAL ANALYSIS (row gaps)
        row_content = np.sum(content_mask, axis=1)  # Sum of content pixels per row
        content_threshold_row = width * 0.1  # At least 10% of row width should have content
        content_rows = row_content > content_threshold_row
        
        # Find vertical content regions (rows)
        v_content_regions = []
        in_content = False
        start = 0
        
        for i, has_content in enumerate(content_rows):
            if has_content and not in_content:
                start = i
                in_content = True
            elif not has_content and in_content:
                v_content_regions.append((start, i))
                in_content = False
        
        if in_content:
            v_content_regions.append((start, len(content_rows)))
        
        # Calculate vertical gaps (between rows)
        v_gaps = []
        for i in range(len(v_content_regions) - 1):
            gap_start = v_content_regions[i][1]
            gap_end = v_content_regions[i + 1][0]
            gap_height = gap_end - gap_start
            v_gaps.append(gap_height)
        
        # Analyze both horizontal and vertical gaps
        h_excessive = False
        v_excessive = False
        max_h_gap = 0
        max_v_gap = 0
        h_gap_pct = 0
        v_gap_pct = 0
        
        # Check horizontal gaps (columns)
        if len(h_gaps) >= 3:  # Should have 3 gaps between 4 columns
            max_h_gap = np.max(h_gaps)
            h_gap_pct = (max_h_gap / width) * 100
            h_excessive_threshold = width * 0.05  # More than 5% is excessive (tighter than before)
            h_excessive = max_h_gap > h_excessive_threshold
        
        # Check vertical gaps (rows)
        if len(v_gaps) >= 3:  # Should have 3 gaps between 4 rows
            max_v_gap = np.max(v_gaps)
            v_gap_pct = (max_v_gap / height) * 100
            v_excessive_threshold = height * 0.05  # More than 5% is excessive
            v_excessive = max_v_gap > v_excessive_threshold
        
        has_excessive_white_space = h_excessive or v_excessive
        
        return {
            'has_excessive_white_space': has_excessive_white_space,
            'h_excessive': h_excessive,
            'v_excessive': v_excessive,
            'max_h_gap': max_h_gap,
            'max_v_gap': max_v_gap,
            'h_gap_percentage': h_gap_pct,
            'v_gap_percentage': v_gap_pct,
            'h_content_regions': len(h_content_regions),
            'v_content_regions': len(v_content_regions),
            'page_width': width,
            'page_height': height,
            'h_gaps': h_gaps,
            'v_gaps': v_gaps,
            'h_content_regions_coords': h_content_regions,
            'v_content_regions_coords': v_content_regions
        }
        
    def save_debug_visualization(self, page: np.ndarray, analysis: Dict, output_path: str):
        """Create a debug visualization showing where white space gaps are detected."""
        debug_page = page.copy()
        height, width = debug_page.shape[:2]
        
        # Draw vertical lines to show horizontal gaps (between columns)
        if 'h_content_regions_coords' in analysis:
            for i, region in enumerate(analysis['h_content_regions_coords']):
                start_x, end_x = region
                # Draw region boundaries in red
                debug_page[:, start_x:start_x+2] = [255, 0, 0]  # Start of content region
                debug_page[:, end_x-2:end_x] = [255, 0, 0]    # End of content region
                
            # Draw gaps in yellow
            for i in range(len(analysis['h_content_regions_coords']) - 1):
                gap_start = analysis['h_content_regions_coords'][i][1]
                gap_end = analysis['h_content_regions_coords'][i + 1][0]
                if gap_end - gap_start > 5:  # Only highlight significant gaps
                    mid_gap = (gap_start + gap_end) // 2
                    debug_page[:, mid_gap-1:mid_gap+1] = [255, 255, 0]  # Yellow gap marker
        
        # Draw horizontal lines to show vertical gaps (between rows)
        if 'v_content_regions_coords' in analysis:
            for i, region in enumerate(analysis['v_content_regions_coords']):
                start_y, end_y = region
                # Draw region boundaries in blue
                debug_page[start_y:start_y+2, :] = [0, 0, 255]  # Start of content region
                debug_page[end_y-2:end_y, :] = [0, 0, 255]    # End of content region
                
            # Draw gaps in orange
            for i in range(len(analysis['v_content_regions_coords']) - 1):
                gap_start = analysis['v_content_regions_coords'][i][1]
                gap_end = analysis['v_content_regions_coords'][i + 1][0]
                if gap_end - gap_start > 5:  # Only highlight significant gaps
                    mid_gap = (gap_start + gap_end) // 2
                    debug_page[mid_gap-1:mid_gap+1, :] = [255, 165, 0]  # Orange gap marker
        
        # Save debug visualization
        debug_path = output_path.replace('.png', '_debug.png')
        cv2.imwrite(debug_path, cv2.cvtColor(debug_page, cv2.COLOR_RGB2BGR))
        print(f"      Debug visualization saved: {debug_path}")
        
        # Print detailed gap information
        if analysis['h_gaps']:
            print(f"      Horizontal gaps (pixels): {analysis['h_gaps']}")
        if analysis['v_gaps']:
            print(f"      Vertical gaps (pixels): {analysis['v_gaps']}")
        
        return debug_path
    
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
            
            # Apply hand-drawn imperfections
            actual_x, actual_y, actual_width, actual_height = self._apply_hand_drawn_imperfections(
                i, x, y, panel_width, panel_height)
            
            # Resize to fit panel with letterboxing for cinematic effect
            resized_img = self._resize_image_to_fit(img, actual_width, actual_height, maintain_aspect=True)
            
            # Center the image in imperfected panel
            img_h, img_w = resized_img.shape[:2]
            center_x = actual_x + (actual_width - img_w) // 2
            center_y = actual_y + (actual_height - img_h) // 2
            
            # Place image
            page[center_y:center_y + img_h, center_x:center_x + img_w] = resized_img
            
            # Add hand-drawn border
            if self.border_width > 0:
                self._draw_hand_drawn_border(page, actual_x, actual_y, actual_width, actual_height, i)
        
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
    
    def _apply_panel_effects(self, img: np.ndarray, panel_index: int, panel_width: int, panel_height: int) -> np.ndarray:
        """Apply comic book effects to a panel based on its content and position."""
        if not self.effects:
            return img
        
        # Detect if this is an action scene
        scene_analysis = self.effects.detect_action_scene(img)
        
        # Apply halftone effect to all panels for comic book look
        img = self.effects.apply_halftone_effect(img, dot_size=3, style='color')
        
        # Panel-specific effects based on position and content
        if panel_index == 0:
            # First panel - establishing shot, add thought bubble
            img = self.effects.add_speech_bubble(
                img,
                position=(panel_width - 100, 50),
                size=(120, 60),
                style='thought'
            )
        
        elif panel_index in [3, 7, 11]:  # Key moments
            # Add speech bubbles to dialogue scenes
            img = self.effects.add_speech_bubble(
                img,
                position=(panel_width // 2, panel_height - 60),
                size=(140, 50),
                style='speech',
                tail_position=(panel_width // 2 - 30, panel_height - 100)
            )
        
        # Add action effects to dynamic scenes
        if scene_analysis['is_action']:
            if scene_analysis['motion_score'] > 0.7:
                # High motion - add speed lines
                img = self.effects.add_action_lines(
                    img,
                    center=(panel_width // 2, panel_height // 2),
                    style='speed',
                    intensity=scene_analysis['motion_score']
                )
            elif scene_analysis['edge_density'] > 0.15:
                # High detail/impact - add zoom lines
                img = self.effects.add_action_lines(
                    img,
                    center=(panel_width // 2, panel_height // 2),
                    style='zoom',
                    intensity=0.6
                )
        
        # Special effects for climax panels
        if panel_index in [12, 13, 14]:  # Near the end
            if scene_analysis['contrast_score'] > 0.6:
                # High contrast dramatic moment
                img = self.effects.add_action_lines(
                    img,
                    center=(panel_width // 2, panel_height // 2),
                    style='impact',
                    intensity=0.5,
                    color=(255, 255, 0)  # Yellow impact lines
                )
        
        return img
    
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
    
    def _apply_hand_drawn_imperfections(self, panel_index: int, x: int, y: int, width: int, height: int) -> Tuple[int, int, int, int]:
        """Apply small random imperfections to panel position and size for hand-drawn look."""
        if not self.hand_drawn_style:
            return x, y, width, height
        
        import random
        random.seed(panel_index * 13 + 27)  # Consistent per panel
        
        # Small random offsets (max 3 pixels in each direction)
        offset_x = random.randint(-3, 3)
        offset_y = random.randint(-3, 3)
        
        # Small size variations (max 4 pixels)
        size_var_w = random.randint(-2, 2)
        size_var_h = random.randint(-2, 2)
        
        return (x + offset_x, y + offset_y, 
                width + size_var_w, height + size_var_h)
    
    def _draw_hand_drawn_border(self, page: np.ndarray, x: int, y: int, width: int, height: int, panel_index: int):
        """Draw irregular hand-drawn style border instead of perfect rectangle."""
        if not self.hand_drawn_style:
            # Fall back to regular border
            cv2.rectangle(page, (x, y), (x + width, y + height), 
                         self.border_color, self.border_width)
            return
        
        import random
        random.seed(panel_index * 17 + 35)  # Consistent per panel
        
        # Create slightly irregular border lines
        thickness = self.border_width
        
        # Top border - add small irregularities
        for px in range(x, x + width):
            wobble = random.randint(-1, 1) if random.random() < 0.3 else 0
            start_y = max(0, y + wobble)
            end_y = min(page.shape[0], start_y + thickness + random.randint(0, 1))
            if start_y < page.shape[0] and px < page.shape[1]:
                page[start_y:end_y, px:px+1] = self.border_color
        
        # Bottom border
        for px in range(x, x + width):
            wobble = random.randint(-1, 1) if random.random() < 0.3 else 0
            end_y = min(page.shape[0], y + height + wobble)
            start_y = max(0, end_y - thickness - random.randint(0, 1))
            if start_y < page.shape[0] and px < page.shape[1]:
                page[start_y:end_y, px:px+1] = self.border_color
        
        # Left border
        for py in range(y, y + height):
            wobble = random.randint(-1, 1) if random.random() < 0.3 else 0
            start_x = max(0, x + wobble)
            end_x = min(page.shape[1], start_x + thickness + random.randint(0, 1))
            if py < page.shape[0] and start_x < page.shape[1]:
                page[py:py+1, start_x:end_x] = self.border_color
        
        # Right border
        for py in range(y, y + height):
            wobble = random.randint(-1, 1) if random.random() < 0.3 else 0
            end_x = min(page.shape[1], x + width + wobble)
            start_x = max(0, end_x - thickness - random.randint(0, 1))
            if py < page.shape[0] and start_x < page.shape[1]:
                page[py:py+1, start_x:end_x] = self.border_color
    
    def _apply_dark_background(self, page: np.ndarray) -> np.ndarray:
        """Convert white background to dark gray after layout analysis is complete."""
        # Convert white background pixels to dark gray
        dark_page = page.copy()
        
        # Find white pixels (or very close to white)
        white_mask = np.all(dark_page >= [250, 250, 250], axis=2)
        
        # Replace white background with dark gray
        dark_page[white_mask] = [45, 45, 50]
        
        return dark_page
    
    def save_page(self, page: np.ndarray, output_path: str):
        """Save the comic page to a file."""
        # Page is already in BGR format from comic filters
        page_bgr = page
        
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


def analyze_folder_margins(
    folder_path: Path,
    sample_count: int = 4,
    margin_threshold: int = 20,
    tolerance: int = 50,
    black_threshold: int = 50,
    min_black_ratio: float = 0.85
) -> Dict:
    """
    Analyze if a folder has consistent black margins across frames.
    
    Args:
        folder_path: Path to folder containing frames
        sample_count: Number of frames to sample for analysis
        margin_threshold: Minimum margin size to consider significant
        tolerance: Tolerance in pixels for margin consistency
        black_threshold: Pixel value threshold for black detection
        min_black_ratio: Minimum ratio of black pixels for margin detection
        
    Returns:
        Dictionary with analysis results:
        {
            'should_crop': bool,
            'margins': tuple (left, right, top, bottom) or None,
            'consistency': str ('consistent', 'inconsistent', 'no_margins')
        }
    """
    frame_files = sorted(folder_path.glob("*.png"))
    
    if len(frame_files) < sample_count:
        return {
            'should_crop': False,
            'margins': None,
            'consistency': 'insufficient_frames'
        }
    
    # Sample frames evenly across the folder
    sample_indices = np.linspace(0, len(frame_files) - 1, sample_count, dtype=int)
    sample_frames = [frame_files[i] for i in sample_indices]
    
    detected_margins = []
    
    for frame_path in sample_frames:
        try:
            # Load frame
            img = cv2.imread(str(frame_path))
            if img is None:
                continue
                
            height, width = img.shape[:2]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Detect margins using similar logic to MarginCropper
            left_margin = _find_vertical_margin(gray, 0, width//2, 1, black_threshold, min_black_ratio)
            right_margin = _find_vertical_margin(gray, width-1, width//2, -1, black_threshold, min_black_ratio)
            top_margin = _find_horizontal_margin(gray, 0, height//2, 1, black_threshold, min_black_ratio)
            bottom_margin = _find_horizontal_margin(gray, height-1, height//2, -1, black_threshold, min_black_ratio)
            
            # Convert right and bottom to actual content boundaries
            right_content_end = right_margin
            bottom_content_end = bottom_margin
            
            # Store as (left, right_content_end, top, bottom_content_end) for cropping
            detected_margins.append((left_margin, right_content_end, top_margin, bottom_content_end))
            
        except Exception as e:
            print(f"Error analyzing frame {frame_path.name}: {e}")
            continue
    
    if not detected_margins:
        return {
            'should_crop': False,
            'margins': None,
            'consistency': 'analysis_failed'
        }
    
    # Check consistency across samples
    margins_array = np.array(detected_margins)
    margin_stds = np.std(margins_array, axis=0)  # Standard deviation for each margin
    margin_means = np.mean(margins_array, axis=0)  # Mean for each margin
    
    # Check if margins are consistent (low standard deviation)
    is_consistent = np.all(margin_stds <= tolerance)
    
    # Check if margins are significant enough to crop
    has_significant_margins = np.any(margin_means >= margin_threshold)
    
    # Special case for horizontal margins: if they're large and consistent, always crop them
    # Don't worry about top/bottom consistency as much
    has_large_horizontal_margins = (margin_means[0] > 200) or (margin_means[1] > 200)
    # Be more lenient with horizontal margins - allow up to 150px variation
    horizontal_tolerance = 150  
    horizontal_margins_consistent = (margin_stds[0] <= horizontal_tolerance) and (margin_stds[1] <= horizontal_tolerance)
    
    # Debug output
    print(f"    Margin analysis: means={margin_means}, stds={margin_stds}")
    print(f"    Horizontal margins consistent: {horizontal_margins_consistent}, Large: {has_large_horizontal_margins}")
    print(f"    All margins consistent: {is_consistent}, Significant: {has_significant_margins}")
    
    # If horizontal margins are large and consistent, crop them regardless of vertical margins
    if has_large_horizontal_margins and horizontal_margins_consistent:
        return {
            'should_crop': True,
            'margins': tuple(margin_means.astype(int)),
            'consistency': 'horizontal_margins_detected'
        }
    elif is_consistent and has_significant_margins:
        return {
            'should_crop': True,
            'margins': tuple(margin_means.astype(int)),
            'consistency': 'consistent'
        }
    elif not has_significant_margins:
        return {
            'should_crop': False,
            'margins': None,
            'consistency': 'no_significant_margins'
        }
    else:
        return {
            'should_crop': False,
            'margins': None,
            'consistency': 'inconsistent'
        }


def _find_vertical_margin(gray_img, start, end, step, black_threshold, min_black_ratio):
    """Find vertical margin by scanning columns."""
    height = gray_img.shape[0]
    
    for x in range(start, end, step):
        column = gray_img[:, x]
        black_pixels = np.sum(column <= black_threshold)
        black_ratio = black_pixels / height
        
        if black_ratio < min_black_ratio:
            return x if step > 0 else x + 1
    
    return end


def _find_horizontal_margin(gray_img, start, end, step, black_threshold, min_black_ratio):
    """Find horizontal margin by scanning rows."""
    width = gray_img.shape[1]
    
    for y in range(start, end, step):
        row = gray_img[y, :]
        black_pixels = np.sum(row <= black_threshold)
        black_ratio = black_pixels / width
        
        if black_ratio < min_black_ratio:
            return y if step > 0 else y + 1
    
    return end


def create_comic_page(
    frames_dir: str,
    output_path: str,
    page_width: int = 2480,
    page_height: int = 3508,
    layout: str = "grid_4x4",
    panel_padding: int = 3,
    page_margin: int = 10
) -> str:
    """
    Convenience function to create a comic page from a directory of frames.
    
    Args:
        frames_dir: Directory containing frame images
        output_path: Path to save the comic page
        page_width: Width of the output page
        page_height: Height of the output page
        layout: Layout style ('grid_4x4', 'varied', 'storyboard')
        panel_padding: Panel padding to use (will be adjusted if cropping occurs)
        page_margin: Page margin to use (will be adjusted if cropping occurs)
        
    Returns:
        Path to the created comic page
    """
    frames_path = Path(frames_dir)
    frame_files = sorted(frames_path.glob("*.png"))
    
    if len(frame_files) < 16:
        print(f"Warning: Only found {len(frame_files)} frames, need 16")
    
    # Analyze folder for margin cropping
    print(f"  Analyzing margins for {frames_path.name}...")
    margin_analysis = analyze_folder_margins(frames_path)
    print(f"  Consistency: {margin_analysis['consistency']}, Should crop: {margin_analysis['should_crop']}")
    
    # Apply margin cropping if needed and adjust spacing
    cropped = False
    adjusted_panel_padding = panel_padding    # Use provided padding
    adjusted_page_margin = page_margin        # Use provided page margin
    
    if margin_analysis['should_crop']:
        print(f"  Applying margin cropping...")
        from margin_cropper import MarginCropper
        
        # Create a temporary cropped frames directory
        cropped_dir = frames_path.parent / f"{frames_path.name}_cropped"
        cropped_dir.mkdir(exist_ok=True)
        
        # Use the first frame as reference and crop all frames
        cropper = MarginCropper(str(frame_files[0]))
        
        # Get original and cropped dimensions to calculate reduction
        import cv2
        original_img = cv2.imread(str(frame_files[0]))
        orig_height, orig_width = original_img.shape[:2]
        
        cropped_paths = cropper.crop_batch(str(frames_path), str(cropped_dir))
        
        # Check cropped dimensions
        cropped_img = cv2.imread(cropped_paths[0])
        crop_height, crop_width = cropped_img.shape[:2]
        
        # Calculate width reduction ratio and adjust both spacing parameters more aggressively
        width_ratio = crop_width / orig_width
        
        # For heavily cropped images, reduce the effective page width to prevent excessive white space
        if width_ratio < 0.6:
            # Reduce effective page width proportionally to the crop amount
            effective_page_width = int(page_width * (0.7 + width_ratio * 0.3))  # Scale page width down
            spacing_reduction_factor = width_ratio * 0.7  # Less aggressive on padding since we're reducing page width
        else:
            effective_page_width = page_width
            spacing_reduction_factor = width_ratio
        
        adjusted_panel_padding = max(1, int(panel_padding * spacing_reduction_factor))      
        adjusted_page_margin = max(3, int(page_margin * spacing_reduction_factor))
        
        print(f"  Cropped {len(cropped_paths)} frames ({orig_width}x{orig_height} → {crop_width}x{crop_height})")
        print(f"  Width ratio: {width_ratio:.2f}, Effective page width: {page_width}px → {effective_page_width}px")
        print(f"  Adjusted spacing - Panel padding: {panel_padding}px → {adjusted_panel_padding}px, Page margin: {page_margin}px → {adjusted_page_margin}px")
        
        # Use cropped frames for comic creation
        frame_files = [Path(p) for p in cropped_paths]
        cropped = True
    else:
        effective_page_width = page_width
        print(f"  No cropping needed - using original spacing: {adjusted_panel_padding}px panel padding, {adjusted_page_margin}px page margin")
    
    creator = ComicLayoutCreator(
        page_width=effective_page_width, 
        page_height=page_height, 
        panel_padding=adjusted_panel_padding,
        page_margin=adjusted_page_margin
    )
    
    # For heavily cropped images with significant width reduction, use content-fitted layout
    if cropped and width_ratio < 0.8:  # Only for significant width reduction (not 1.00 ratios)
        print(f"  Using content-fitted grid layout for heavily cropped images (ratio: {width_ratio:.2f})")
        page = creator._create_content_fitted_grid_layout(frame_files)
    else:
        if cropped:
            print(f"  Using standard grid layout (minor cropping, ratio: {width_ratio:.2f})")
        page = creator.create_page(frame_files, layout=layout)
    
    # Automatically analyze the generated layout for excessive white space and adapt if needed
    white_space_analysis = creator._analyze_layout_white_space(page)
    if white_space_analysis['has_excessive_white_space']:
        h_gap_pct = white_space_analysis['h_gap_percentage']
        v_gap_pct = white_space_analysis['v_gap_percentage']
        h_excessive = white_space_analysis['h_excessive']
        v_excessive = white_space_analysis['v_excessive']
        
        gaps_desc = []
        if h_excessive:
            gaps_desc.append(f"horizontal: {h_gap_pct:.1f}%")
        if v_excessive:
            gaps_desc.append(f"vertical: {v_gap_pct:.1f}%")
        
        print(f"  ⚠️  DETECTED EXCESSIVE WHITE SPACE: {', '.join(gaps_desc)}")
        print(f"      Automatically adapting layout for SUPER MINIMAL spacing...")
        
        # Ultra-aggressive reduction - aim for virtually zero spacing
        h_reduction = min(h_gap_pct / 100, 0.9) if h_excessive else 0  # Up to 90% reduction
        v_reduction = min(v_gap_pct / 100, 0.9) if v_excessive else 0  # Up to 90% reduction
        
        # Apply ultra-aggressive reductions for near-zero spacing
        tight_effective_page_width = int(effective_page_width * (1 - h_reduction * 0.85))  # More aggressive width reduction
        tight_effective_page_height = int(page_height * (1 - v_reduction * 0.75))  # More aggressive height reduction
        tight_panel_padding = 0  # Zero padding between panels
        tight_page_margin = 1  # Minimal page margin
        
        print(f"      Super tight retry: Page {effective_page_width}x{page_height} → {tight_effective_page_width}x{tight_effective_page_height}")
        print(f"      Super tight spacing: Panel padding → {tight_panel_padding}px, Page margin → {tight_page_margin}px")
        
        # Create new creator with super tight parameters
        tight_creator = ComicLayoutCreator(
            page_width=tight_effective_page_width,
            page_height=tight_effective_page_height,
            panel_padding=tight_panel_padding,
            page_margin=tight_page_margin
        )
        
        # Always use content-fitted layout for super tight spacing
        print(f"      Using content-fitted layout for super minimal spacing...")
        page = tight_creator._create_content_fitted_grid_layout(frame_files)
        
        # Re-analyze the adapted layout
        retry_analysis = tight_creator._analyze_layout_white_space(page)
        
        # Debug visualization disabled to avoid saving unnecessary files
        # debug_path = tight_creator.save_debug_visualization(page, retry_analysis, output_path)
        
        if retry_analysis['has_excessive_white_space']:
            retry_h_gap = retry_analysis['h_gap_percentage']
            retry_v_gap = retry_analysis['v_gap_percentage']
            print(f"      ⚠️  Improved but still has gaps: H:{retry_h_gap:.1f}% V:{retry_v_gap:.1f}% (was H:{h_gap_pct:.1f}% V:{v_gap_pct:.1f}%)")
            # Debug image disabled
        else:
            print(f"      ✅ FIXED: Achieved super minimal spacing! H:{retry_analysis['h_gap_percentage']:.1f}% V:{retry_analysis['v_gap_percentage']:.1f}%")
        
    else:
        h_gap_pct = white_space_analysis['h_gap_percentage']
        v_gap_pct = white_space_analysis['v_gap_percentage']
        print(f"  ✅ White space analysis: OK (H:{h_gap_pct:.1f}% V:{v_gap_pct:.1f}%)")
    
    # Apply dark background after all layout analysis is complete
    page = creator._apply_dark_background(page)
    
    creator.save_page(page, output_path)
    
    return output_path