"""
Arducam Depth Camera Preview with Depth Filtering

This script provides a real-time depth camera preview with the following features:
- Original depth preview with confidence filtering
- Filtered depth preview with configurable depth threshold
- Interactive mouse selection for distance measurement
- Real-time adjustment of confidence and depth threshold values

The depth filtering feature allows users to hide pixels beyond a specified depth threshold,
making it easier to focus on objects within a specific distance range.

Author: Arducam
Modified: Added depth filtering functionality
"""

import cv2
import numpy as np
import ArducamDepthCamera as ac

# Maximum distance range for the depth camera (in millimeters)
# Valid values are 2000mm or 4000mm depending on camera configuration
MAX_DISTANCE = 2000


class UserRect:
    """
    A utility class to represent rectangular regions for mouse selection.
    
    This class stores the coordinates of a rectangular region defined by mouse clicks
    and provides convenient properties for accessing the rectangle in different formats
    (OpenCV rectangle format, numpy slice format, etc.).
    """
    
    def __init__(self) -> None:
        """Initialize an empty rectangle with all coordinates set to 0."""
        self.start_x = 0  # Left edge of the rectangle
        self.start_y = 0  # Top edge of the rectangle
        self.end_x = 0    # Right edge of the rectangle
        self.end_y = 0    # Bottom edge of the rectangle

    @property
    def rect(self):
        """
        Get the rectangle in OpenCV format (x, y, width, height).
        
        Returns:
            tuple: (x, y, width, height) suitable for cv2.rectangle()
        """
        return (
            self.start_x,
            self.start_y,
            self.end_x - self.start_x,
            self.end_y - self.start_y,
        )

    @property
    def slice(self):
        """
        Get the rectangle as numpy slice indices for array indexing.
        
        Returns:
            tuple: (slice(y_start, y_end), slice(x_start, x_end)) for numpy array slicing
        """
        return (slice(self.start_y, self.end_y), slice(self.start_x, self.end_x))

    @property
    def empty(self):
        """
        Check if the rectangle is empty (has zero area).
        
        Returns:
            bool: True if the rectangle has zero area, False otherwise
        """
        return self.start_x == self.end_x and self.start_y == self.end_y


# Global configuration variables
confidence_value = 90  # Minimum confidence threshold for pixel display (0-255)
depth_threshold = 2000  # Maximum depth threshold in millimeters for filtering

# Global rectangle objects for mouse interaction
selectRect = UserRect()  # Rectangle selected by mouse click (for distance measurement)
followRect = UserRect()  # Rectangle that follows mouse cursor (visual feedback)


def getPreviewRGB(preview: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    """
    Apply confidence filtering to the depth preview image.
    
    This function filters out pixels with low confidence values by setting them to black.
    Only pixels with confidence above the global confidence_value threshold are displayed.
    
    Args:
        preview (np.ndarray): The color-mapped depth image (BGR format)
        confidence (np.ndarray): The confidence data array corresponding to each pixel
        
    Returns:
        np.ndarray: The filtered preview image with low-confidence pixels set to black
    """
    # Replace any NaN values with zeros to prevent display issues
    preview = np.nan_to_num(preview)
    # Set pixels with low confidence to black (0, 0, 0)
    preview[confidence < confidence_value] = (0, 0, 0)
    return preview


def getFilteredPreviewRGB(preview: np.ndarray, confidence: np.ndarray, depth_data: np.ndarray) -> np.ndarray:
    """
    Apply both confidence and depth threshold filtering to the depth preview image.
    
    This function filters out pixels based on two criteria:
    1. Low confidence values (same as getPreviewRGB)
    2. Depth values beyond the specified threshold
    
    Args:
        preview (np.ndarray): The color-mapped depth image (BGR format)
        confidence (np.ndarray): The confidence data array corresponding to each pixel
        depth_data (np.ndarray): The raw depth data array in millimeters
        
    Returns:
        np.ndarray: The filtered preview image with low-confidence and distant pixels set to black
    """
    # Replace any NaN values with zeros to prevent display issues
    preview = np.nan_to_num(preview)
    # Filter out pixels with low confidence
    preview[confidence < confidence_value] = (0, 0, 0)
    # Filter out pixels beyond depth threshold
    preview[depth_data > depth_threshold] = (0, 0, 0)
    return preview


def on_mouse(event, x, y, flags, param):
    """
    Handle mouse events for interactive depth measurement.
    
    This callback function is triggered by mouse events in the preview windows.
    It creates small rectangular regions around the mouse cursor for visual feedback
    and distance measurement.
    
    Args:
        event: OpenCV mouse event type (e.g., cv2.EVENT_LBUTTONDOWN)
        x (int): X coordinate of the mouse cursor
        y (int): Y coordinate of the mouse cursor
        flags: Additional mouse event flags
        param: Additional parameters (not used)
    """
    global selectRect, followRect

    if event == cv2.EVENT_LBUTTONDOWN:
        # Mouse button pressed - no action needed here
        pass

    elif event == cv2.EVENT_LBUTTONUP:
        # Mouse button released - create a selection rectangle for distance measurement
        # Create an 8x8 pixel rectangle centered on the click point
        selectRect.start_x = x - 4
        selectRect.start_y = y - 4
        selectRect.end_x = x + 4
        selectRect.end_y = y + 4
    else:
        # Mouse moved - update the follow rectangle for visual feedback
        # Create an 8x8 pixel rectangle centered on the cursor
        followRect.start_x = x - 4
        followRect.start_y = y - 4
        followRect.end_x = x + 4
        followRect.end_y = y + 4


def on_confidence_changed(value):
    """
    Callback function for the confidence trackbar.
    
    Updates the global confidence threshold when the user adjusts the trackbar.
    This affects which pixels are displayed based on their confidence values.
    
    Args:
        value (int): New confidence threshold value (0-255)
    """
    global confidence_value
    confidence_value = value


def on_depth_threshold_changed(value):
    """
    Callback function for the depth threshold trackbar.
    
    Updates the global depth threshold when the user adjusts the trackbar.
    This affects which pixels are displayed in the filtered preview window.
    Pixels with depth values greater than this threshold will be hidden.
    
    Args:
        value (int): New depth threshold value in millimeters (0 to MAX_DISTANCE)
    """
    global depth_threshold
    depth_threshold = value


def usage(argv0):
    """
    Display usage information for the script.
    
    Args:
        argv0 (str): The name of the script (typically sys.argv[0])
    """
    print("Usage: python " + argv0 + " [options]")
    print("Available options are:")
    print(" -d        Choose the video to use")


def main():
    """
    Main function that initializes the camera and runs the depth preview application.
    
    This function:
    1. Initializes the Arducam depth camera
    2. Sets up OpenCV windows and trackbars
    3. Runs the main processing loop to capture and display depth data
    4. Handles user interaction and cleanup
    """
    print("Arducam Depth Camera Demo.")
    print("  SDK version:", ac.__version__)

    # Initialize the camera object
    cam = ac.ArducamCamera()
    cfg_path = None  # Configuration file path (currently not used)
    # cfg_path = "file.cfg"  # Uncomment to use a specific config file

    # Define colors for drawing rectangles on the preview
    black_color = (0, 0, 0)    # BGR color for selection rectangle
    white_color = (255, 255, 255)  # BGR color for follow rectangle

    # Attempt to open the camera connection
    ret = 0
    if cfg_path is not None:
        # Open camera with configuration file
        ret = cam.openWithFile(cfg_path, 0)
    else:
        # Open camera with default CSI connection
        ret = cam.open(ac.Connection.CSI, 0)
    
    if ret != 0:
        print("Failed to open camera. Error code:", ret)
        return

    # Start the camera to begin capturing depth frames
    ret = cam.start(ac.FrameType.DEPTH)
    if ret != 0:
        print("Failed to start camera. Error code:", ret)
        cam.close()
        return

    # Set the maximum distance range for the camera
    cam.setControl(ac.Control.RANGE, MAX_DISTANCE)
    # Get the actual range value (may differ from MAX_DISTANCE)
    r = cam.getControl(ac.Control.RANGE)

    # Get camera information and display resolution
    info = cam.getCameraInfo()
    print(f"Camera resolution: {info.width}x{info.height}")

    # Create the main preview window
    cv2.namedWindow("preview", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("preview", on_mouse)
    
    # Create the filtered preview window for depth threshold filtering
    cv2.namedWindow("filtered_preview", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("filtered_preview", on_mouse)

    # Add confidence trackbar (only available for VGA devices)
    if info.device_type == ac.DeviceType.VGA:
        # Only VGA devices support confidence data
        cv2.createTrackbar(
            "confidence", "preview", confidence_value, 255, on_confidence_changed
        )
    
    # Add depth threshold trackbar to the filtered preview window
    cv2.createTrackbar(
        "depth_threshold", "filtered_preview", depth_threshold, MAX_DISTANCE, on_depth_threshold_changed
    )

    # Main processing loop - capture and display depth frames
    while True:
        # Request a new frame from the camera (timeout: 2000ms)
        frame = cam.requestFrame(2000)
        
        # Process the frame if it's valid depth data
        if frame is not None and isinstance(frame, ac.DepthData):
            # Extract depth and confidence data from the frame
            depth_buf = frame.depth_data      # Raw depth values in millimeters
            confidence_buf = frame.confidence_data  # Confidence values (0-255)

            # === Create the original preview image ===
            # Convert depth values to 8-bit grayscale (0-255)
            result_image = (depth_buf * (255.0 / r)).astype(np.uint8)
            # Apply rainbow color map for better visualization
            result_image = cv2.applyColorMap(result_image, cv2.COLORMAP_RAINBOW)
            # Apply confidence filtering (hide low-confidence pixels)
            result_image = getPreviewRGB(result_image, confidence_buf)
            
            # === Create the filtered preview image ===
            # Start with the same depth-to-color conversion
            filtered_image = (depth_buf * (255.0 / r)).astype(np.uint8)
            # Apply rainbow color map
            filtered_image = cv2.applyColorMap(filtered_image, cv2.COLORMAP_RAINBOW)
            # Apply both confidence and depth threshold filtering
            filtered_image = getFilteredPreviewRGB(filtered_image, confidence_buf, depth_buf)

            # === Prepare confidence display ===
            # Normalize confidence data for display (0-1 range)
            cv2.normalize(confidence_buf, confidence_buf, 1, 0, cv2.NORM_MINMAX)
            # Display the confidence map
            cv2.imshow("preview_confidence", confidence_buf)

            # === Add interactive rectangles to original preview ===
            # Draw white rectangle that follows mouse cursor
            cv2.rectangle(result_image, followRect.rect, white_color, 1)
            # Draw black rectangle for selected area (if any)
            if not selectRect.empty:
                cv2.rectangle(result_image, selectRect.rect, black_color, 2)
                # Calculate and print average distance in selected area
                print("select Rect distance:", np.mean(depth_buf[selectRect.slice]))

            # Display the original preview
            cv2.imshow("preview", result_image)
            
            # === Add interactive rectangles to filtered preview ===
            # Draw white rectangle that follows mouse cursor
            cv2.rectangle(filtered_image, followRect.rect, white_color, 1)
            # Draw black rectangle for selected area (if any)
            if not selectRect.empty:
                cv2.rectangle(filtered_image, selectRect.rect, black_color, 2)
            
            # Display the filtered preview
            cv2.imshow("filtered_preview", filtered_image)
            
            # Release the frame to free memory
            cam.releaseFrame(frame)

        # Check for user input (non-blocking, 1ms timeout)
        key = cv2.waitKey(1)
        if key == ord("q"):
            # User pressed 'q' - exit the application
            break

    # Cleanup: stop camera and close connection
    cam.stop()
    cam.close()


# Entry point of the script
if __name__ == "__main__":
    # Run the main application when script is executed directly
    main()
