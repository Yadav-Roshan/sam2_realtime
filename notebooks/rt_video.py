"""
Real-time video segmentation using SAM2 (Segment Anything Model 2).
Supports both point-based and bounding box-based prompting for object segmentation.
"""

import sys
import time
from typing import Tuple, Optional
from configure_logging import logger

import cv2
import numpy as np
import torch
from PIL import Image
from sam2.build_sam import build_sam2_camera_predictor
from frame_reader import FFmpegFrameReader


def setup_cuda() -> None:
    """Configure CUDA settings for optimal performance with SAM2."""
    torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    logger.info("CUDA settings configured successfully")


def setup_sam2(checkpoint_path: str, config_path: str):
    """Initialize SAM2 model with specified checkpoint and configuration.
    
    Args:
        checkpoint_path: Path to the SAM2 model checkpoint
        config_path: Path to the model configuration file
    
    Returns:
        SAM2 predictor instance
    """
    logger.info(f"Initializing SAM2 with checkpoint: {checkpoint_path}")
    return build_sam2_camera_predictor(config_path, checkpoint_path)


def setup_video(video_path: str, target_size: Tuple[int, int]) -> Tuple:
    """Initialize video capture using FFmpegFrameReader and read first frame.
    
    Args:
        video_path: Path to the input video file/stream
        target_size: Desired frame size as (width, height)
    
    Returns:
        Tuple of (FFmpegFrameReader instance, first frame)
    """
    logger.info(f"Setting up video capture from: {video_path}")
    reader = FFmpegFrameReader(input_path=video_path, target_size=target_size, fps=8)
    ret, frame = reader.read()
    if not ret:
        logger.error("Failed to read first frame")
        raise ValueError("Failed to read first frame")
    logger.debug(f"First frame read successfully, shape: {frame.shape}")
    return reader, frame


class BoundingBoxDrawer:
    """Handles drawing and capturing bounding box inputs from user."""
    
    def __init__(self):
        self.bbox = None
        self.drawing = False
        self.start_point = None
        self.temp_frame = None

    def draw_callback(self, event: int, x: int, y: int, flags: int, param) -> None:
        """Mouse callback function for drawing bounding box.
        
        Args:
            event: Mouse event type
            x, y: Mouse coordinates
            flags: Additional flags
            param: Additional parameters
        """
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            img_copy = self.temp_frame.copy()
            cv2.rectangle(img_copy, self.start_point, (x, y), (0, 255, 0), 2)
            cv2.imshow("First Frame - Draw BBox", img_copy)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.bbox = [self.start_point, (x, y)]
            cv2.rectangle(self.temp_frame, self.start_point, (x, y), (0, 255, 0), 2)
            cv2.imshow("First Frame - Draw BBox", self.temp_frame)

    def get_bbox(self, frame: np.ndarray) -> np.ndarray:
        """Get bounding box coordinates from user input.
        
        Args:
            frame: Input frame to draw on
            
        Returns:
            Array of bounding box coordinates [[x1,y1], [x2,y2]]
        """
        self.temp_frame = frame.copy()
        window_name = "First Frame - Draw BBox"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, self.draw_callback)
        cv2.imshow(window_name, self.temp_frame)
        cv2.waitKey(0)
        cv2.destroyWindow(window_name)
        
        if self.bbox is None:
            raise ValueError("No bounding box was drawn.")
        return np.array([self.bbox], dtype=np.float32)


class PointSelector:
    """Handles selection of points for positive/negative prompts."""
    
    def __init__(self):
        self.points = []
        self.labels = []
        self.temp_frame = None

    def point_callback(self, event: int, x: int, y: int, flags: int, param) -> None:
        """Mouse callback function for point selection.
        
        Args:
            event: Mouse event type
            x, y: Mouse coordinates
            flags: Additional flags
            param: Additional parameters
        """
        if event == cv2.EVENT_LBUTTONDOWN:  # Left click for positive point
            self.points.append([x, y])
            self.labels.append(1)
            cv2.circle(self.temp_frame, (x, y), 3, (0, 255, 0), -1)
            cv2.imshow("First Frame - Select Points", self.temp_frame)
        elif event == cv2.EVENT_RBUTTONDOWN:  # Right click for negative point
            self.points.append([x, y])
            self.labels.append(0)
            cv2.circle(self.temp_frame, (x, y), 5, (0, 0, 255), -1)
            cv2.imshow("First Frame - Select Points", self.temp_frame)

    def get_points(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Get points and their labels from user input.
        
        Args:
            frame: Input frame to draw on
            
        Returns:
            Tuple of (points array, labels array)
        """
        self.temp_frame = frame.copy()
        window_name = "First Frame - Select Points"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, self.point_callback)
        print("Left click for positive points, right click for negative points. Press any key when done.")
        cv2.imshow(window_name, self.temp_frame)
        cv2.waitKey(0)
        cv2.destroyWindow(window_name)
        
        if not self.points:
            raise ValueError("No points were selected.")
        return np.array(self.points, dtype=np.float32), np.array(self.labels, dtype=np.int32)


def get_prompt_type_visual(frame: np.ndarray) -> bool:
    """Display prompt type selection on OpenCV window.
    
    Args:
        frame: Input frame to draw instructions on
        
    Returns:
        Boolean indicating if point-based prompting was selected
    """
    instruction_frame = frame.copy()
    h, w = instruction_frame.shape[:2]
    
    # Create semi-transparent overlay
    overlay = instruction_frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    instruction_frame = cv2.addWeighted(overlay, 0.5, instruction_frame, 0.5, 0)
    
    # Add instructions
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 1.0
    thickness = 2
    line_spacing = 50
    
    instructions = [
        "Select Prompt Type:",
        "Press 'p' for Points",
        "Press 'b' for Bounding Box",
        "Press 'q' to quit"
    ]
    
    # Calculate center position
    y_start = h // 2 - (len(instructions) * line_spacing) // 2
    
    for i, text in enumerate(instructions):
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        x = (w - text_size[0]) // 2
        y = y_start + i * line_spacing
        cv2.putText(instruction_frame, text, (x, y), font, font_scale, (255, 255, 255), thickness)
    
    window_name = "Prompt Selection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, instruction_frame)
    
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('p'):
            cv2.destroyWindow(window_name)
            return True
        elif key == ord('b'):
            cv2.destroyWindow(window_name)
            return False
        elif key == ord('q'):
            logger.info("User quit during prompt selection")
            cv2.destroyWindow(window_name)
            sys.exit(0)


def process_frame(frame: np.ndarray, mask_logits: torch.Tensor, fps: float = None) -> np.ndarray:
    """Process frame with segmentation mask overlay and FPS display.
    
    Args:
        frame: Input video frame
        mask_logits: Prediction mask logits from SAM2
        fps: Current FPS to display
        
    Returns:
        Frame with segmentation overlay and FPS
    """
    # Existing mask processing
    mask = (mask_logits[0] > 0.0).cpu().numpy()
    h, w = mask.shape[-2:]
    mask = mask.reshape(h, w).astype(np.uint8)
    
    overlay_frame = frame.copy()
    overlay_color = np.array([255, 0, 0], dtype=np.uint8)
    for i in range(3):
        overlay_frame[:,:,i] = np.where(mask == 1, overlay_color[i], overlay_frame[:,:,i])

    # Add FPS display
    if fps is not None:
        # Position the FPS text in the top-right corner
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(
            overlay_frame,
            fps_text,
            (overlay_frame.shape[1] - 120, 30),  # position
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,  # font scale
            (0, 255, 0),  # color: green
            2,  # thickness
            cv2.LINE_AA
        )
    
    return overlay_frame


def main(video_path:str, target_size:Tuple[int, int]):
    """Main execution function for real-time video segmentation."""
    logger.info("Starting real-time video segmentation")
    
    # Initialize CUDA and SAM2
    setup_cuda()
    predictor = setup_sam2(
        "checkpoints/sam2.1_hiera_large.pt",
        "configs/sam2.1/sam2.1_hiera_l.yaml"
    )
    reader = None
    try:
        # Setup video capture using FFmpegFrameReader
        reader, frame = setup_video(video_path=video_path, target_size=target_size)
        cv2.namedWindow('Segmented', cv2.WINDOW_NORMAL)

        # Initialize first frame and get user prompt
        predictor.load_first_frame(frame)
        using_point = get_prompt_type_visual(frame)
        logger.info(f"Using {'point' if using_point else 'bbox'} based prompting")
        
        # Handle initial prompting based on user selection
        if using_point:
            point_selector = PointSelector()
            points, labels = point_selector.get_points(frame)
            _, out_obj_ids, out_mask_logits = predictor.add_new_prompt(
                frame_idx=0, obj_id=1, points=points, labels=labels
            )
        else:
            bbox_drawer = BoundingBoxDrawer()
            bbox = bbox_drawer.get_bbox(frame)
            _, out_obj_ids, out_mask_logits = predictor.add_new_prompt(
                frame_idx=0, obj_id=1, bbox=bbox
            )

        # Initialize FPS calculation variables
        prev_time = time.time()
        fps = 0
        alpha = 0.1  # EMA smoothing factor

        # Main video processing loop
        frame_idx = 1
        logger.info("Starting video processing loop")
        while True:
            ret, frame = reader.read()
            if not ret:
                logger.warning("Failed to read frame, stopping")
                break
                
            out_obj_ids, out_mask_logits = predictor.track(frame)
            
            # Calculate FPS
            current_time = time.time()
            fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else fps
            # Smooth FPS using exponential moving average
            fps = alpha * fps + (1 - alpha) * fps
            prev_time = current_time
            
            overlay_frame = process_frame(frame, out_mask_logits, fps)
            cv2.imshow('Segmented', overlay_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                logger.info("User requested stop")
                break
            
            frame_idx += 1

    except Exception as e:
        logger.exception(f"Error during video processing: {str(e)}")
        raise
    finally:
        # Cleanup
        if reader:
            reader.cleanup()
        cv2.destroyAllWindows()
        logger.info("Cleanup completed")


if __name__ == "__main__":
    try:
        target_size = (1024, 576)
        # video_path = r"rtsp://Onvif_test:Admin@123@10.7.100.1:554/live/BCE332AF-837C-42B8-9266-BDBDBD639A23"
        video_path = r"/home/aiserver04/Documents/CV/CCTV/roshan/segment-anything-2-real-time/cl2_2.mp4"
        logger.info(f"Starting application with video size: {target_size}")
        main(video_path=video_path, target_size=target_size)
    except Exception as e:
        logger.exception("Application failed")
        sys.exit(1)
