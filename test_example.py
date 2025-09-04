"""
Example script demonstrating the frame extraction functionality.
This can be run standalone to test the framework.
"""

from frame_extractor import FrameExtractor, extract_frames_from_video
from pathlib import Path


def test_frame_extraction():
    """Test the frame extraction with a sample video."""
    
    # Example paths (update these for your test)
    video_path = "sample_video.mp4"  # Replace with your test video
    output_dir = "test_output"
    
    print("Comic Strip Frame Extractor - Test Example")
    print("=" * 50)
    
    # Check if video exists
    if not Path(video_path).exists():
        print(f"\nNote: Test video '{video_path}' not found.")
        print("Please update the video_path variable with a valid video file.")
        print("\nExample usage:")
        print("-" * 30)
        print("from frame_extractor import extract_frames_from_video")
        print()
        print("frames = extract_frames_from_video(")
        print("    video_path='your_video.mp4',")
        print("    output_dir='output/frames',")
        print("    num_frames=16")
        print(")")
        return
    
    try:
        # Initialize extractor
        extractor = FrameExtractor(num_frames=16)
        
        # Get video info
        print("\nVideo Information:")
        print("-" * 30)
        info = extractor.get_video_info(video_path)
        for key, value in info.items():
            print(f"{key}: {value}")
        
        # Extract frames
        print("\nExtracting frames...")
        print("-" * 30)
        frames = extractor.extract_frames(
            video_path=video_path,
            output_dir=output_dir,
            prefix="test"
        )
        
        print(f"\nSuccess! Extracted {len(frames)} frames")
        print(f"Frames saved to: {output_dir}/")
        
        # List extracted frames
        print("\nExtracted frame files:")
        for i, frame_path in enumerate(frames[:5], 1):
            print(f"  {i}. {Path(frame_path).name}")
        if len(frames) > 5:
            print(f"  ... and {len(frames) - 5} more")
        
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    test_frame_extraction()