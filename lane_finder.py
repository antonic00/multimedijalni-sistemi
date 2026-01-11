"""
Advanced Lane Finding Pipeline

This module implements a complete lane detection system using computer vision
techniques including camera calibration, perspective transformation, and
polynomial fitting for lane lines.

Features:
    - Camera calibration using chessboard images
    - Distortion correction
    - Color and gradient thresholding for lane detection
    - Perspective transformation (bird's eye view)
    - Sliding window search for lane pixels
    - Polynomial fitting for smooth lane curves
    - Temporal smoothing for video processing
    - Curvature and vehicle position calculation

Usage:
    >>> from lane_finder import LaneFinder
    >>> finder = LaneFinder()
    >>> finder.calibrate()
    >>> result = finder.process_image(image)
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import numpy as np
import cv2
import glob
import os
import pickle
from moviepy.editor import VideoFileClip

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    'LaneFinder',
    'Line',
    'calibrate_camera',
    'undistort',
    'combined_threshold',
    'get_perspective_transform_matrices',
]


# =============================================================================
# CONFIGURATION CONSTANTS
# =============================================================================

# Camera calibration defaults
CHESSBOARD_NX = 9  # Number of inside corners in x direction
CHESSBOARD_NY = 6  # Number of inside corners in y direction

# Meters per pixel conversions (approximate for highway driving)
YM_PER_PIX = 30 / 720   # meters per pixel in y dimension
XM_PER_PIX = 3.7 / 700  # meters per pixel in x dimension (standard lane width)

# Sliding window parameters
N_WINDOWS = 9           # Number of sliding windows
WINDOW_MARGIN_RATIO = 0.08  # Window width as ratio of image width
MIN_PIX_RECENTER = 50   # Minimum pixels needed to recenter window

# Yellow detection thresholds (HSV)
YELLOW_HSV_LOWER = np.array([15, 80, 100])
YELLOW_HSV_UPPER = np.array([35, 255, 255])

# Lane fit smoothing
LINE_HISTORY_FRAMES = 10  # Number of frames to average for smoothing

# Polynomial fit constraints
MAX_CURVATURE_COEFF = 0.005  # Maximum allowed quadratic coefficient (relaxed for sharper curves)
MAX_FIT_DIFF = np.array([0.002, 2.0, 150])  # Max change between frames [a, b, c]


# ============================================================================
# CAMERA CALIBRATION
# ============================================================================

def calibrate_camera(calibration_images_path, nx=9, ny=6, show_corners=False):
    """
    Calibrate camera using chessboard images.
    
    Args:
        calibration_images_path: Path pattern to calibration images (e.g., 'camera_cal/calibration*.jpg')
        nx: Number of inside corners in x direction
        ny: Number of inside corners in y direction
        show_corners: If True, display images with detected corners
        
    Returns:
        ret: Calibration success flag
        mtx: Camera matrix
        dist: Distortion coefficients
        rvecs: Rotation vectors
        tvecs: Translation vectors
    """
    # Prepare object points (0,0,0), (1,0,0), (2,0,0) ... (nx-1, ny-1, 0)
    objp = np.zeros((ny * nx, 3), np.float32)
    objp[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2)
    
    # Arrays to store object points and image points
    objpoints = []  # 3D points in real world space
    imgpoints = []  # 2D points in image plane
    
    # Get list of calibration images
    images = glob.glob(calibration_images_path)
    
    if len(images) == 0:
        raise FileNotFoundError(f"No calibration images found at {calibration_images_path}")
    
    img_size = None
    
    for fname in images:
        img = cv2.imread(fname)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        if img_size is None:
            img_size = (gray.shape[1], gray.shape[0])
        
        # Find chessboard corners
        ret, corners = cv2.findChessboardCorners(gray, (nx, ny), None)
        
        if ret:
            objpoints.append(objp)
            imgpoints.append(corners)
            
            if show_corners:
                cv2.drawChessboardCorners(img, (nx, ny), corners, ret)
                cv2.imshow('Corners', img)
                cv2.waitKey(500)
    
    if show_corners:
        cv2.destroyAllWindows()
    
    # Calibrate camera
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, img_size, None, None
    )
    
    return ret, mtx, dist, rvecs, tvecs


def undistort(img, mtx, dist):
    """Apply distortion correction to an image."""
    return cv2.undistort(img, mtx, dist, None, mtx)


def save_calibration(mtx, dist, filename='calibration.pkl'):
    """Save calibration data to a pickle file."""
    calibration_data = {'mtx': mtx, 'dist': dist}
    with open(filename, 'wb') as f:
        pickle.dump(calibration_data, f)
    print(f"Calibration data saved to {filename}")


def load_calibration(filename='calibration.pkl'):
    """Load calibration data from a pickle file."""
    with open(filename, 'rb') as f:
        calibration_data = pickle.load(f)
    return calibration_data['mtx'], calibration_data['dist']


# ============================================================================
# COLOR AND GRADIENT THRESHOLDING
# ============================================================================

def abs_sobel_thresh(img, orient='x', sobel_kernel=3, thresh=(0, 255)):
    """
    Apply Sobel operator in x or y direction and threshold.
    
    Args:
        img: Input image (grayscale or color)
        orient: 'x' or 'y' direction
        sobel_kernel: Kernel size for Sobel operator
        thresh: (min, max) threshold tuple
        
    Returns:
        Binary image
    """
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img
    
    if orient == 'x':
        sobel = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=sobel_kernel)
    else:
        sobel = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=sobel_kernel)
    
    abs_sobel = np.absolute(sobel)
    scaled = np.uint8(255 * abs_sobel / np.max(abs_sobel))
    
    binary = np.zeros_like(scaled)
    binary[(scaled >= thresh[0]) & (scaled <= thresh[1])] = 1
    
    return binary


def mag_thresh(img, sobel_kernel=3, thresh=(0, 255)):
    """
    Apply magnitude thresholding on gradient.
    
    Args:
        img: Input image
        sobel_kernel: Kernel size for Sobel operator
        thresh: (min, max) threshold tuple
        
    Returns:
        Binary image
    """
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img
    
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=sobel_kernel)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=sobel_kernel)
    
    magnitude = np.sqrt(sobelx**2 + sobely**2)
    scaled = np.uint8(255 * magnitude / np.max(magnitude))
    
    binary = np.zeros_like(scaled)
    binary[(scaled >= thresh[0]) & (scaled <= thresh[1])] = 1
    
    return binary


def dir_thresh(img, sobel_kernel=3, thresh=(0, np.pi/2)):
    """
    Apply direction thresholding on gradient.
    
    Args:
        img: Input image
        sobel_kernel: Kernel size for Sobel operator
        thresh: (min, max) threshold tuple in radians
        
    Returns:
        Binary image
    """
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img
    
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=sobel_kernel)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=sobel_kernel)
    
    direction = np.arctan2(np.absolute(sobely), np.absolute(sobelx))
    
    binary = np.zeros_like(direction)
    binary[(direction >= thresh[0]) & (direction <= thresh[1])] = 1
    
    return binary.astype(np.uint8)


def hls_select(img, channel='s', thresh=(0, 255)):
    """
    Apply color threshold on HLS color space.
    
    Args:
        img: Input RGB image
        channel: 'h', 'l', or 's'
        thresh: (min, max) threshold tuple
        
    Returns:
        Binary image
    """
    hls = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)
    
    if channel == 'h':
        channel_img = hls[:, :, 0]
    elif channel == 'l':
        channel_img = hls[:, :, 1]
    else:  # 's'
        channel_img = hls[:, :, 2]
    
    binary = np.zeros_like(channel_img)
    binary[(channel_img >= thresh[0]) & (channel_img <= thresh[1])] = 1
    
    return binary


def lab_select(img, channel='b', thresh=(0, 255)):
    """
    Apply color threshold on LAB color space.
    Useful for detecting yellow lines (b channel).
    
    Args:
        img: Input RGB image
        channel: 'l', 'a', or 'b'
        thresh: (min, max) threshold tuple
        
    Returns:
        Binary image
    """
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    
    if channel == 'l':
        channel_img = lab[:, :, 0]
    elif channel == 'a':
        channel_img = lab[:, :, 1]
    else:  # 'b'
        channel_img = lab[:, :, 2]
    
    binary = np.zeros_like(channel_img)
    binary[(channel_img >= thresh[0]) & (channel_img <= thresh[1])] = 1
    
    return binary


def hsv_yellow_select(img):
    """
    Detect yellow lane lines using HSV color space.
    
    HSV is more robust for yellow detection across varying lighting conditions
    than RGB or other color spaces.
    
    Args:
        img: Input RGB image
        
    Returns:
        Binary image with yellow pixels highlighted
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, YELLOW_HSV_LOWER, YELLOW_HSV_UPPER)
    binary = np.zeros_like(mask)
    binary[mask > 0] = 1
    return binary


def create_roi_mask(img_shape):
    """
    Create a region of interest mask that focuses on the road surface.
    This excludes trees, sky, and other areas that can cause false positives.
    
    Args:
        img_shape: Shape of the image (height, width, ...)
        
    Returns:
        Binary mask where 1 = region of interest
    """
    height, width = img_shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    
    # Define a polygon that covers the road surface area
    # Vertices form a trapezoid focused on the lane area
    # Tighter on the left to avoid guardrails/trees but still capture yellow line
    # The yellow line typically starts around x=180-200 at bottom, so start at 0.18*width
    vertices = np.array([[
        (int(width * 0.18), height),              # Bottom left - tighter to avoid guardrail
        (int(width * 0.44), int(height * 0.62)),  # Top left
        (int(width * 0.56), int(height * 0.62)),  # Top right
        (int(width * 0.92), height),              # Bottom right
    ]], dtype=np.int32)
    
    cv2.fillPoly(mask, vertices, 1)
    return mask


def _create_shadow_mask(img):
    """
    Create a mask to reject shadow regions.
    
    Shadows typically have low saturation and low-to-medium lightness.
    This helps avoid detecting shadow edges as lane lines.
    
    Args:
        img: Input RGB image
        
    Returns:
        Binary mask where 1 = NOT a shadow (safe to use)
    """
    hls = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)
    l_channel = hls[:, :, 1]
    s_channel = hls[:, :, 2]
    
    # Shadow regions: low saturation AND medium lightness
    # We want to REJECT these areas
    shadow = (s_channel < 40) & (l_channel > 40) & (l_channel < 180)
    
    # Return mask where 1 = NOT shadow
    not_shadow = np.ones_like(l_channel)
    not_shadow[shadow] = 0
    
    return not_shadow


def combined_threshold(img):
    """
    Combine multiple thresholding techniques for robust lane detection.
    
    Args:
        img: Input RGB image
        
    Returns:
        Binary image with combined thresholds
    """
    # Sobel X gradient
    sobel_x = abs_sobel_thresh(img, orient='x', sobel_kernel=3, thresh=(20, 100))
    
    # Sobel Y gradient
    sobel_y = abs_sobel_thresh(img, orient='y', sobel_kernel=3, thresh=(20, 100))
    
    # Magnitude threshold
    mag_binary = mag_thresh(img, sobel_kernel=3, thresh=(30, 100))
    
    # Direction threshold
    dir_binary = dir_thresh(img, sobel_kernel=15, thresh=(0.7, 1.3))
    
    # S channel from HLS (good for both white and yellow lines)
    s_binary = hls_select(img, channel='s', thresh=(170, 255))
    
    # L channel from HLS (good for white lines) - slightly relaxed to catch dashed whites
    l_binary = hls_select(img, channel='l', thresh=(200, 255))

    # R channel (good for bright white lane markings on asphalt)
    r = img[:, :, 0]
    r_binary = np.zeros_like(r)
    r_binary[r >= 200] = 1
    
    # B channel from LAB (good for yellow lines) - lowered threshold for better detection
    b_binary = lab_select(img, channel='b', thresh=(145, 200))
    
    # HSV-based yellow detection (more robust across lighting conditions)
    yellow_binary = hsv_yellow_select(img)
    
    # Combine thresholds
    combined = np.zeros_like(sobel_x)
    
    # Gradient combination
    gradient_combined = ((sobel_x == 1) & (sobel_y == 1)) | \
                       ((mag_binary == 1) & (dir_binary == 1))
    
    # Color combination - now includes HSV yellow
    color_combined = (s_binary == 1) | (l_binary == 1) | (b_binary == 1) | \
                    (r_binary == 1) | (yellow_binary == 1)
    
    # Final combination
    combined[(gradient_combined) | (color_combined)] = 1
    
    # Apply shadow rejection to reduce false detections from tree shadows
    shadow_mask = _create_shadow_mask(img)
    combined = combined & shadow_mask
    
    # Apply ROI mask to exclude trees, sky, and other noise sources
    roi_mask = create_roi_mask(img.shape)
    combined = combined & roi_mask

    # Light morphology to connect dashed segments / reduce small gaps
    combined_u8 = combined.astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    combined_u8 = cv2.morphologyEx(combined_u8, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    return combined_u8


# ============================================================================
# PERSPECTIVE TRANSFORM
# ============================================================================

def get_perspective_transform_matrices(img_size):
    """
    Get perspective transform matrices for bird's eye view.
    
    Args:
        img_size: (width, height) of the image
        
    Returns:
        M: Perspective transform matrix
        Minv: Inverse perspective transform matrix
        src: Source points
        dst: Destination points
    """
    width, height = img_size
    
    # Source points - trapezoid focused on ego lane only.
    # IMPORTANT: many assets in this repo are 960x540, while others are 1280x720.
    # Using absolute pixel coordinates breaks the warp for 960x540 frames, so we
    # express points as ratios (tuned on 1280x720, scaled to the current size).
    #
    # Tuned (1280x720) reference - adjusted tighter on left to avoid guardrail/trees:
    #   BL=(250, h-10), TL=(590, 0.64h), TR=(690, 0.64h), BR=(1040, h-10)
    # Converted to ratios:
    bl_x, tl_x, tr_x, br_x = 250 / 1280, 590 / 1280, 690 / 1280, 1040 / 1280
    top_y, bot_y = 0.64, 1.0 - (10 / 720)
    src = np.float32([
        [width * bl_x, height * bot_y],   # Bottom left
        [width * tl_x, height * top_y],   # Top left
        [width * tr_x, height * top_y],   # Top right
        [width * br_x, height * bot_y],   # Bottom right
    ])
    
    # Destination points (rectangle for bird's eye view)
    offset = width * 0.25
    dst = np.float32([
        [offset, height],                  # Bottom left
        [offset, 0],                       # Top left
        [width - offset, 0],               # Top right
        [width - offset, height],          # Bottom right
    ])
    
    M = cv2.getPerspectiveTransform(src, dst)
    Minv = cv2.getPerspectiveTransform(dst, src)
    
    return M, Minv, src, dst


def warp_perspective(img, M):
    """
    Apply perspective transform to image.
    
    Args:
        img: Input image
        M: Perspective transform matrix
        
    Returns:
        Warped image
    """
    img_size = (img.shape[1], img.shape[0])
    return cv2.warpPerspective(img, M, img_size, flags=cv2.INTER_LINEAR)


# ============================================================================
# LANE DETECTION
# ============================================================================

def find_lane_pixels_histogram(binary_warped, yellow_warped=None):
    """
    Find lane pixels using histogram and sliding window approach.
    
    Args:
        binary_warped: Binary warped image
        yellow_warped: Optional yellow-only warped binary for left lane initialization
        
    Returns:
        leftx, lefty: Pixel coordinates of left lane
        rightx, righty: Pixel coordinates of right lane
        out_img: Visualization image
    """
    # Take histogram of bottom half of image
    histogram = np.sum(binary_warped[binary_warped.shape[0]//2:, :], axis=0)
    
    # Create output image for visualization
    out_img = np.dstack((binary_warped, binary_warped, binary_warped)) * 255
    
    # Find peaks.
    # On some frames (e.g. test2/test3), multiple right-side lane markings exist;
    # a naive "right half" search can latch onto the *adjacent* lane. We restrict
    # the right search window using an expected lane width in warped space.
    width = histogram.shape[0]
    midpoint = width // 2
    
    # LEFT LANE: Use yellow detection if available (more reliable for yellow lines)
    # This avoids getting confused by guardrail/tree noise on the left side
    left_search_start = int(width * 0.05)
    left_search_end = int(width * 0.45)
    
    if yellow_warped is not None:
        yellow_hist = np.sum(yellow_warped[yellow_warped.shape[0]//2:, :], axis=0)
        yellow_peak = np.max(yellow_hist[left_search_start:left_search_end])
        if yellow_peak > 50:  # Use yellow detection if we have enough yellow pixels
            leftx_base = np.argmax(yellow_hist[left_search_start:left_search_end]) + left_search_start
        else:
            leftx_base = np.argmax(histogram[left_search_start:left_search_end]) + left_search_start
    else:
        leftx_base = np.argmax(histogram[left_search_start:left_search_end]) + left_search_start
    
    # Right lane search: around expected right position relative to left.
    expected_lane_width = int(width * 0.5)  # with our dst, lanes should be ~0.5*width apart
    expected_right = leftx_base + expected_lane_width
    right_half_window = int(width * 0.15)
    right_search_start = int(np.clip(expected_right - right_half_window, midpoint, width - 1))
    right_search_end = int(np.clip(expected_right + right_half_window, right_search_start + 1, width))
    rightx_base = np.argmax(histogram[right_search_start:right_search_end]) + right_search_start
    
    # Sliding window parameters (scale with resolution)
    nwindows = N_WINDOWS
    margin = int(binary_warped.shape[1] * WINDOW_MARGIN_RATIO)
    minpix = MIN_PIX_RECENTER
    
    window_height = binary_warped.shape[0] // nwindows
    
    # Get all nonzero pixels from combined binary (for right lane)
    nonzero = binary_warped.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])
    
    # For left lane, prefer yellow-only pixels to avoid guardrail/tree noise
    use_yellow_for_left = yellow_warped is not None and np.sum(yellow_warped) > 500
    if use_yellow_for_left:
        yellow_nonzero = yellow_warped.nonzero()
        yellow_nonzeroy = np.array(yellow_nonzero[0])
        yellow_nonzerox = np.array(yellow_nonzero[1])
    else:
        yellow_nonzeroy = nonzeroy
        yellow_nonzerox = nonzerox
    
    # Current positions
    leftx_current = leftx_base
    rightx_current = rightx_base
    
    # Lists for lane pixel coordinates (not indices)
    left_lane_x = []
    left_lane_y = []
    right_lane_inds = []
    
    # Slide through windows
    for window in range(nwindows):
        # Window boundaries
        win_y_low = binary_warped.shape[0] - (window + 1) * window_height
        win_y_high = binary_warped.shape[0] - window * window_height
        
        win_xleft_low = leftx_current - margin
        win_xleft_high = leftx_current + margin
        win_xright_low = rightx_current - margin
        win_xright_high = rightx_current + margin
        
        # Draw windows for visualization
        cv2.rectangle(out_img, (win_xleft_low, win_y_low),
                     (win_xleft_high, win_y_high), (0, 255, 0), 2)
        cv2.rectangle(out_img, (win_xright_low, win_y_low),
                     (win_xright_high, win_y_high), (0, 255, 0), 2)
        
        # Find LEFT lane pixels from yellow-only detection
        good_left_mask = ((yellow_nonzeroy >= win_y_low) & (yellow_nonzeroy < win_y_high) &
                         (yellow_nonzerox >= win_xleft_low) & (yellow_nonzerox < win_xleft_high))
        left_lane_x.append(yellow_nonzerox[good_left_mask])
        left_lane_y.append(yellow_nonzeroy[good_left_mask])
        
        # Find RIGHT lane pixels from combined binary
        good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                          (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)).nonzero()[0]
        right_lane_inds.append(good_right_inds)
        
        # Recenter next window
        if np.sum(good_left_mask) > minpix:
            leftx_current = np.int32(np.mean(yellow_nonzerox[good_left_mask]))
        if len(good_right_inds) > minpix:
            rightx_current = np.int32(np.mean(nonzerox[good_right_inds]))
    
    # Concatenate left lane coordinates
    leftx = np.concatenate(left_lane_x)
    lefty = np.concatenate(left_lane_y)
    
    # Concatenate right lane indices and extract coordinates
    right_lane_inds = np.concatenate(right_lane_inds)
    rightx = nonzerox[right_lane_inds]
    righty = nonzeroy[right_lane_inds]
    
    return leftx, lefty, rightx, righty, out_img


def _lane_fits_look_reasonable(left_fitx, right_fitx, img_width, left_fit=None, right_fit=None):
    """
    Basic sanity checks to catch obvious bad fits.
    Works in warped space (x coordinates in the warped binary image).
    
    Args:
        left_fitx: X coordinates for left lane polynomial
        right_fitx: X coordinates for right lane polynomial
        img_width: Width of the image
        left_fit: Left lane polynomial coefficients (optional)
        right_fit: Right lane polynomial coefficients (optional)
        
    Returns:
        True if fits look reasonable, False otherwise
    """
    if left_fitx is None or right_fitx is None:
        return False
    
    # Ensure arrays have values
    if len(left_fitx) == 0 or len(right_fitx) == 0:
        return False

    # Right lane should be to the right of left lane across the image
    # Allow a small percentage of overlap for sharp curves
    overlap_ratio = np.sum(right_fitx <= left_fitx) / len(right_fitx)
    if overlap_ratio > 0.1:  # More than 10% overlap is bad
        return False

    # Lane width in warped space should be roughly stable.
    # With our dst choice (offset=0.25w), expected warped lane width is ~0.5w.
    width = right_fitx - left_fitx
    expected = img_width * 0.5
    median_width = np.median(width)
    
    # Allow wider range for challenging videos
    if median_width < expected * 0.4 or median_width > expected * 1.6:
        return False
    
    # Check that the lane width doesn't vary too wildly from bottom to top
    # (prevents one lane from curving wildly while the other is straight)
    # Relaxed constraint for sharp curves
    width_std = np.std(width)
    if width_std > expected * 0.35:
        return False
    
    # Check polynomial curvature isn't too extreme (prevents wild S-curves)
    if left_fit is not None and abs(left_fit[0]) > MAX_CURVATURE_COEFF:
        return False
    
    if right_fit is not None and abs(right_fit[0]) > MAX_CURVATURE_COEFF:
        return False

    return True


def find_lane_pixels_from_prior(binary_warped, left_fit, right_fit, margin=100):
    """
    Find lane pixels using previous polynomial fit.
    
    Args:
        binary_warped: Binary warped image
        left_fit: Previous left lane polynomial coefficients
        right_fit: Previous right lane polynomial coefficients
        margin: Search margin around previous fit
        
    Returns:
        leftx, lefty: Pixel coordinates of left lane
        rightx, righty: Pixel coordinates of right lane
        out_img: Visualization image
    """
    nonzero = binary_warped.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])
    
    # Find pixels within margin of previous fit
    left_lane_inds = ((nonzerox > (left_fit[0] * (nonzeroy**2) + 
                                    left_fit[1] * nonzeroy + 
                                    left_fit[2] - margin)) & 
                      (nonzerox < (left_fit[0] * (nonzeroy**2) + 
                                    left_fit[1] * nonzeroy + 
                                    left_fit[2] + margin)))
    
    right_lane_inds = ((nonzerox > (right_fit[0] * (nonzeroy**2) + 
                                     right_fit[1] * nonzeroy + 
                                     right_fit[2] - margin)) & 
                       (nonzerox < (right_fit[0] * (nonzeroy**2) + 
                                     right_fit[1] * nonzeroy + 
                                     right_fit[2] + margin)))
    
    leftx = nonzerox[left_lane_inds]
    lefty = nonzeroy[left_lane_inds]
    rightx = nonzerox[right_lane_inds]
    righty = nonzeroy[right_lane_inds]
    
    # Create visualization image
    out_img = np.dstack((binary_warped, binary_warped, binary_warped)) * 255
    
    return leftx, lefty, rightx, righty, out_img


def fit_polynomial(leftx, lefty, rightx, righty, img_shape):
    """
    Fit 2nd order polynomial to lane pixels.
    
    Args:
        leftx, lefty: Left lane pixel coordinates
        rightx, righty: Right lane pixel coordinates
        img_shape: Shape of the image
        
    Returns:
        left_fit: Left lane polynomial coefficients
        right_fit: Right lane polynomial coefficients
        left_fitx: X values for left lane polynomial
        right_fitx: X values for right lane polynomial
        ploty: Y values for plotting
    """
    def _edge_points(x, y, *, y_bin=20, side="left"):
        """
        Reduce a thick lane stripe to a single edge point per y-bin.
        - For left lane, we want the inner edge => rightmost x (high percentile).
        - For right lane, we want the inner edge => leftmost x (low percentile).
        """
        if x is None or y is None or len(x) == 0 or len(y) == 0:
            return x, y

        x = np.asarray(x)
        y = np.asarray(y)

        # Bin y to reduce noise / thickness effects
        bins = (y // y_bin).astype(np.int32)
        uniq = np.unique(bins)

        xs = []
        ys = []
        q = 90 if side == "left" else 10

        for b in uniq:
            mask = bins == b
            xb = x[mask]
            yb = y[mask]
            if xb.size < 10:
                continue
            xs.append(np.percentile(xb, q))
            ys.append(np.mean(yb))

        if len(xs) < 6:
            # Not enough points; fall back to original pixels
            return x, y

        return np.array(xs), np.array(ys)

    # Use edge points to avoid fitting the "center" of thick stripes (esp. yellow lines)
    leftx_fit, lefty_fit = _edge_points(leftx, lefty, y_bin=20, side="left")
    rightx_fit, righty_fit = _edge_points(rightx, righty, y_bin=20, side="right")

    # Fit polynomials
    if len(lefty_fit) > 0 and len(leftx_fit) > 0:
        left_fit = np.polyfit(lefty_fit, leftx_fit, 2)
    else:
        left_fit = None
        
    if len(righty_fit) > 0 and len(rightx_fit) > 0:
        right_fit = np.polyfit(righty_fit, rightx_fit, 2)
    else:
        right_fit = None
    
    # Generate y values for plotting
    ploty = np.linspace(0, img_shape[0] - 1, img_shape[0])
    
    # Calculate x values
    if left_fit is not None:
        left_fitx = left_fit[0] * ploty**2 + left_fit[1] * ploty + left_fit[2]
    else:
        left_fitx = None
        
    if right_fit is not None:
        right_fitx = right_fit[0] * ploty**2 + right_fit[1] * ploty + right_fit[2]
    else:
        right_fitx = None
    
    return left_fit, right_fit, left_fitx, right_fitx, ploty


def visualize_lane_detection(binary_warped, leftx, lefty, rightx, righty,
                             left_fitx, right_fitx, ploty):
    """
    Create visualization of lane detection.
    
    Args:
        binary_warped: Binary warped image
        leftx, lefty: Left lane pixel coordinates
        rightx, righty: Right lane pixel coordinates
        left_fitx, right_fitx: Fitted polynomial x values
        ploty: Y values for plotting
        
    Returns:
        Visualization image
    """
    out_img = np.dstack((binary_warped, binary_warped, binary_warped)) * 255
    
    # Color lane pixels
    out_img[lefty, leftx] = [255, 0, 0]   # Red for left lane
    out_img[righty, rightx] = [0, 0, 255]  # Blue for right lane
    
    # Draw polynomial fit
    if left_fitx is not None:
        for i in range(len(ploty)):
            x = int(left_fitx[i])
            y = int(ploty[i])
            if 0 <= x < out_img.shape[1] and 0 <= y < out_img.shape[0]:
                cv2.circle(out_img, (x, y), 2, (0, 255, 0), -1)
                
    if right_fitx is not None:
        for i in range(len(ploty)):
            x = int(right_fitx[i])
            y = int(ploty[i])
            if 0 <= x < out_img.shape[1] and 0 <= y < out_img.shape[0]:
                cv2.circle(out_img, (x, y), 2, (0, 255, 0), -1)
    
    return out_img


# ============================================================================
# CURVATURE AND POSITION CALCULATION
# ============================================================================

def calculate_curvature(ploty, left_fit, right_fit):
    """
    Calculate radius of curvature in meters.
    
    Uses the formula: R = (1 + (dy/dx)^2)^(3/2) / |d²y/dx²|
    
    Args:
        ploty: Y values for the lane
        left_fit: Left lane polynomial coefficients
        right_fit: Right lane polynomial coefficients
        
    Returns:
        left_curverad: Left lane radius of curvature in meters
        right_curverad: Right lane radius of curvature in meters
    """
    y_eval = np.max(ploty)
    
    if left_fit is not None:
        left_fitx = left_fit[0] * ploty**2 + left_fit[1] * ploty + left_fit[2]
        left_fit_cr = np.polyfit(ploty * YM_PER_PIX, left_fitx * XM_PER_PIX, 2)
        left_curverad = ((1 + (2 * left_fit_cr[0] * y_eval * YM_PER_PIX + 
                              left_fit_cr[1])**2)**1.5) / np.absolute(2 * left_fit_cr[0])
    else:
        left_curverad = 0
        
    if right_fit is not None:
        right_fitx = right_fit[0] * ploty**2 + right_fit[1] * ploty + right_fit[2]
        right_fit_cr = np.polyfit(ploty * YM_PER_PIX, right_fitx * XM_PER_PIX, 2)
        right_curverad = ((1 + (2 * right_fit_cr[0] * y_eval * YM_PER_PIX + 
                               right_fit_cr[1])**2)**1.5) / np.absolute(2 * right_fit_cr[0])
    else:
        right_curverad = 0
    
    return left_curverad, right_curverad


def calculate_vehicle_position(img_width, left_fit, right_fit, ploty):
    """
    Calculate vehicle position with respect to lane center.
    
    Assumes the camera is mounted at the center of the vehicle.
    
    Args:
        img_width: Width of the image
        left_fit: Left lane polynomial coefficients
        right_fit: Right lane polynomial coefficients
        ploty: Y values for the lane
        
    Returns:
        offset: Vehicle offset from center in meters (positive = right of center)
    """
    y_eval = np.max(ploty)
    
    # Calculate lane x positions at bottom
    if left_fit is not None:
        left_x = left_fit[0] * y_eval**2 + left_fit[1] * y_eval + left_fit[2]
    else:
        left_x = 0
        
    if right_fit is not None:
        right_x = right_fit[0] * y_eval**2 + right_fit[1] * y_eval + right_fit[2]
    else:
        right_x = img_width
    
    # Lane center
    lane_center = (left_x + right_x) / 2
    
    # Image center (assumed vehicle center)
    img_center = img_width / 2
    
    # Offset in meters
    offset = (img_center - lane_center) * XM_PER_PIX
    
    return offset


# ============================================================================
# DRAWING FUNCTIONS
# ============================================================================

def draw_lane(undist, binary_warped, left_fitx, right_fitx, ploty, Minv):
    """
    Draw detected lane area on original image.
    
    Args:
        undist: Undistorted original image
        binary_warped: Binary warped image
        left_fitx: X values for left lane polynomial
        right_fitx: X values for right lane polynomial
        ploty: Y values for plotting
        Minv: Inverse perspective transform matrix
        
    Returns:
        Image with lane area drawn
    """
    # Create blank image for lane
    warp_zero = np.zeros_like(binary_warped).astype(np.uint8)
    color_warp = np.dstack((warp_zero, warp_zero, warp_zero))
    
    if left_fitx is None or right_fitx is None:
        return undist
    
    # Clip lane x values to image boundaries to prevent overflow
    width = binary_warped.shape[1]
    left_fitx = np.clip(left_fitx, 0, width - 1)
    right_fitx = np.clip(right_fitx, 0, width - 1)
    
    # Create polygon points
    pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
    pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
    pts = np.hstack((pts_left, pts_right))
    
    # Draw lane area
    cv2.fillPoly(color_warp, np.int_([pts]), (0, 255, 0))
    
    # Draw lane lines
    pts_left_int = np.int32(pts_left)
    pts_right_int = np.int32(np.array([np.transpose(np.vstack([right_fitx, ploty]))]))
    
    # Draw lane boundary lines with a resolution-scaled thickness so they don't
    # visually “bleed” outside the markings on smaller frames.
    line_thickness = max(8, int(undist.shape[1] * 0.012))  # ~15px @1280w
    cv2.polylines(color_warp, pts_left_int, False, (255, 150, 0), thickness=line_thickness)
    cv2.polylines(color_warp, pts_right_int, False, (150, 150, 255), thickness=line_thickness)
    
    # Warp back to original perspective
    newwarp = cv2.warpPerspective(color_warp, Minv, 
                                   (undist.shape[1], undist.shape[0]))
    
    # Combine with original image
    result = cv2.addWeighted(undist, 1, newwarp, 0.28, 0)
    
    return result


def add_text_overlay(img, curvature, offset):
    """
    Add curvature and position text to image.
    
    Args:
        img: Input image
        curvature: Radius of curvature in meters
        offset: Vehicle offset from center in meters
        
    Returns:
        Image with text overlay
    """
    # Curvature text
    if curvature > 10000:
        curve_text = "Radius of Curvature: Straight"
    else:
        curve_text = f"Radius of Curvature = {int(curvature)}(m)"
    
    # Position text
    if offset > 0:
        position_text = f"Vehicle is {abs(offset):.2f}m right of center"
    else:
        position_text = f"Vehicle is {abs(offset):.2f}m left of center"
    
    # Add text
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, curve_text, (50, 50), font, 1.2, (255, 255, 255), 2)
    cv2.putText(img, position_text, (50, 100), font, 1.2, (255, 255, 255), 2)
    
    return img


# ============================================================================
# LANE LINE CLASS FOR VIDEO PROCESSING
# ============================================================================

class Line:
    """
    Track lane line characteristics across video frames.
    
    Maintains a history of polynomial fits and performs temporal smoothing
    to reduce jitter in lane detection.
    
    Attributes:
        detected: Whether lane was successfully detected in the last frame
        best_fit: Averaged polynomial coefficients over recent frames
        current_fit: Most recent polynomial fit
    """
    
    def __init__(self, n_frames: int = LINE_HISTORY_FRAMES):
        """
        Initialize line tracker.
        
        Args:
            n_frames: Number of frames to average for smoothing
        """
        self.detected = False
        self.recent_fits: list = []
        self.n_frames = n_frames
        self.best_fit = None
        self.current_fit = None
        self._diffs = np.array([0, 0, 0], dtype='float')
    
    def update(self, fit):
        """
        Update line tracking with a new polynomial fit.
        
        Validates that the new fit isn't too different from the previous
        fit to avoid sudden jumps in detection.
        
        Args:
            fit: New polynomial coefficients [a, b, c] for ax² + bx + c
        """
        if fit is not None:
            if self.best_fit is not None:
                self._diffs = np.abs(fit - self.best_fit)
            
            # Check if fit is valid (not too different from previous)
            if self.best_fit is None or np.all(self._diffs < MAX_FIT_DIFF):
                self.detected = True
                self.current_fit = fit
                self.recent_fits.append(fit)
                
                if len(self.recent_fits) > self.n_frames:
                    self.recent_fits.pop(0)
                
                self.best_fit = np.mean(self.recent_fits, axis=0)
            else:
                self.detected = False
        else:
            self.detected = False
    
    def get_fit(self):
        """
        Get the best available polynomial fit.
        
        Returns:
            Averaged fit if available, otherwise the current fit
        """
        return self.best_fit if self.best_fit is not None else self.current_fit
    
    def reset(self):
        """Reset line tracking state."""
        self.detected = False
        self.recent_fits = []
        self.best_fit = None
        self.current_fit = None
        self._diffs = np.array([0, 0, 0], dtype='float')


# ============================================================================
# MAIN PIPELINE
# ============================================================================

class LaneFinder:
    """
    Main lane finding pipeline class.
    
    This class encapsulates the complete lane detection pipeline including
    camera calibration, image processing, and video processing with
    temporal smoothing.
    
    Example:
        >>> finder = LaneFinder()
        >>> finder.calibrate()
        >>> result = finder.process_image(image)
        >>> finder.process_video('input.mp4', 'output.mp4')
    """
    
    def __init__(self, calibration_images_path: str = 'camera_cal/calibration*.jpg'):
        """
        Initialize the lane finder.
        
        Args:
            calibration_images_path: Glob pattern to find calibration images
        """
        self.mtx = None
        self.dist = None
        self.M = None
        self.Minv = None
        self._perspective_img_size = None
        self.left_line = Line()
        self.right_line = Line()
        self.calibration_images_path = calibration_images_path
        
    def calibrate(self, show_corners: bool = False, force_recalibrate: bool = False):
        """
        Calibrate camera or load existing calibration.
        
        Args:
            show_corners: If True, display detected chessboard corners
            force_recalibrate: If True, recalibrate even if saved data exists
        """
        calibration_file = 'calibration.pkl'
        
        if os.path.exists(calibration_file) and not force_recalibrate:
            print("Loading existing calibration...")
            self.mtx, self.dist = load_calibration(calibration_file)
        else:
            print("Calibrating camera...")
            ret, self.mtx, self.dist, _, _ = calibrate_camera(
                self.calibration_images_path, 
                nx=CHESSBOARD_NX, 
                ny=CHESSBOARD_NY, 
                show_corners=show_corners
            )
            save_calibration(self.mtx, self.dist, calibration_file)
        
        print("Calibration complete!")
    
    def reset(self):
        """Reset line tracking state for processing a new video/image sequence."""
        self.left_line.reset()
        self.right_line.reset()
        self.M = None
        self.Minv = None
        self._perspective_img_size = None
    
    def process_image(self, img, debug=False):
        """
        Process a single image through the lane finding pipeline.
        
        Args:
            img: Input RGB image
            debug: If True, return intermediate results
            
        Returns:
            Processed image with lane overlay
        """
        # Get image size and calculate transform matrices if needed.
        # Important: videos in this repo have mixed resolutions (960x540 and 1280x720),
        # so we must recompute M/Minv when the frame size changes.
        img_size = (img.shape[1], img.shape[0])
        if self.M is None or self.Minv is None or self._perspective_img_size != img_size:
            self.M, self.Minv, _, _ = get_perspective_transform_matrices(img_size)
            self._perspective_img_size = img_size
        
        # Step 1: Undistort
        undist = undistort(img, self.mtx, self.dist)
        
        # Step 2: Apply color and gradient thresholding
        binary = combined_threshold(undist)
        
        # Step 2b: Get yellow-only detection for left lane initialization
        # This helps avoid guardrail/tree noise when finding the left (yellow) lane
        yellow_binary = hsv_yellow_select(undist)
        
        # Step 3: Perspective transform
        binary_warped = warp_perspective(binary, self.M)
        yellow_warped = warp_perspective(yellow_binary, self.M)
        
        # Step 4: Find lane pixels
        used_prior = self.left_line.detected and self.right_line.detected
        if used_prior:
            # Use prior fit
            leftx, lefty, rightx, righty, out_img = find_lane_pixels_from_prior(
                binary_warped, 
                self.left_line.get_fit(), 
                self.right_line.get_fit()
            )
        else:
            # Use histogram method with yellow detection for left lane
            leftx, lefty, rightx, righty, out_img = find_lane_pixels_histogram(binary_warped, yellow_warped)
        
        # Step 5: Fit polynomial (1st pass)
        left_fit, right_fit, left_fitx, right_fitx, ploty = fit_polynomial(
            leftx, lefty, rightx, righty, binary_warped.shape
        )
        
        # Calculate detection confidence based on number of pixels found
        min_pixels_for_confidence = 500
        left_confidence = min(1.0, len(leftx) / min_pixels_for_confidence) if leftx is not None else 0
        right_confidence = min(1.0, len(rightx) / min_pixels_for_confidence) if rightx is not None else 0
        detection_confidence = (left_confidence + right_confidence) / 2

        # Optional refinement (2nd pass):
        # After an initial histogram fit, re-select pixels around the fit with a tighter
        # margin and refit. This reduces noise and tends to fix "slightly off" overlays.
        if (not used_prior) and left_fit is not None and right_fit is not None:
            refine_margin = int(binary_warped.shape[1] * 0.03)  # ~38px @1280, ~29px @960
            leftx2, lefty2, rightx2, righty2, _ = find_lane_pixels_from_prior(
                binary_warped, left_fit, right_fit, margin=refine_margin
            )
            left_fit2, right_fit2, left_fitx2, right_fitx2, _ = fit_polynomial(
                leftx2, lefty2, rightx2, righty2, binary_warped.shape
            )

            if _lane_fits_look_reasonable(left_fitx2, right_fitx2, binary_warped.shape[1], left_fit2, right_fit2):
                left_fit, right_fit = left_fit2, right_fit2
                left_fitx, right_fitx = left_fitx2, right_fitx2
        
        # Update line tracking
        self.left_line.update(left_fit)
        self.right_line.update(right_fit)
        
        # Use smoothed fits
        left_fit = self.left_line.get_fit()
        right_fit = self.right_line.get_fit()
        
        def _eval_poly_stable(fit, ploty_vals, y_min_data):
            """Evaluate polynomial but avoid wild extrapolation above the highest detected pixels."""
            if fit is None:
                return None

            y_min_data = float(y_min_data) if y_min_data is not None else 0.0

            # Standard quadratic evaluation
            x = fit[0] * ploty_vals**2 + fit[1] * ploty_vals + fit[2]

            # For y < y_min_data (towards top of image), switch to linear extrapolation
            # using slope at y_min_data to avoid "wrapping" when pixels are sparse.
            mask = ploty_vals < y_min_data
            if np.any(mask):
                dy = ploty_vals[mask] - y_min_data
                slope = 2 * fit[0] * y_min_data + fit[1]
                x0 = fit[0] * y_min_data**2 + fit[1] * y_min_data + fit[2]
                x[mask] = x0 + slope * dy

            return x

        # Recalculate fitx with smoothed fits, stabilizing the far-range (top) where pixels are sparse
        y_min_left = float(np.min(lefty)) if lefty is not None and len(lefty) else None
        y_min_right = float(np.min(righty)) if righty is not None and len(righty) else None
        left_fitx = _eval_poly_stable(left_fit, ploty, y_min_left)
        right_fitx = _eval_poly_stable(right_fit, ploty, y_min_right)
        
        # Step 6: Calculate curvature and position
        left_curverad, right_curverad = calculate_curvature(ploty, left_fit, right_fit)
        curvature = (left_curverad + right_curverad) / 2
        offset = calculate_vehicle_position(img.shape[1], left_fit, right_fit, ploty)
        
        # Step 7: Draw lane (only if detection is confident enough)
        # Skip drawing if confidence is too low or fits look unreasonable
        fits_reasonable = _lane_fits_look_reasonable(left_fitx, right_fitx, binary_warped.shape[1], left_fit, right_fit)
        
        if detection_confidence > 0.3 and fits_reasonable:
            result = draw_lane(undist, binary_warped, left_fitx, right_fitx, ploty, self.Minv)
        else:
            # Low confidence - don't draw lane overlay, just return undistorted image
            result = undist.copy()
        
        # Step 8: Add text overlay
        result = add_text_overlay(result, curvature, offset)
        
        if debug:
            return result, {
                'undistorted': undist,
                'binary': binary,
                'binary_warped': binary_warped,
                'lane_pixels': out_img,
                'left_fitx': left_fitx,
                'right_fitx': right_fitx,
                'ploty': ploty,
                'curvature': curvature,
                'offset': offset
            }
        
        return result
    
    def process_video(self, input_path: str, output_path: str):
        """
        Process a video through the lane finding pipeline.
        
        Args:
            input_path: Path to input video
            output_path: Path to save output video
        """
        self.reset()
        
        clip = VideoFileClip(input_path)
        processed_clip = clip.fl_image(self.process_image)
        processed_clip.write_videofile(output_path, audio=False)


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    """Main function to run the lane finding pipeline."""
    # Initialize lane finder
    finder = LaneFinder(calibration_images_path='camera_cal/calibration*.jpg')
    
    # Calibrate camera
    finder.calibrate()
    
    # Create output directories
    os.makedirs('output_images', exist_ok=True)
    os.makedirs('output_videos', exist_ok=True)
    
    # Process test images
    print("\nProcessing test images...")
    test_images = glob.glob('test_images/*.jpg')
    
    for img_path in test_images:
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        result = finder.process_image(img)
        
        # Save result
        output_name = os.path.basename(img_path).replace('.jpg', '_output.jpg')
        output_path = os.path.join('output_images', output_name)
        cv2.imwrite(output_path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
        print(f"  Saved: {output_path}")
        
        # Reset line tracking between images
        finder.reset()
    
    # Process test videos
    print("\nProcessing test videos...")
    test_videos = glob.glob('test_videos/project_video*.mp4') + glob.glob('test_videos/challenge*.mp4')
    
    for video_path in sorted(test_videos):
        output_name = os.path.basename(video_path).replace('.mp4', '_output.mp4')
        output_path = os.path.join('output_videos', output_name)
        
        print(f"  Processing: {video_path}")
        finder.process_video(video_path, output_path)
        print(f"  Saved: {output_path}")
    
    print("\nLane finding complete!")


if __name__ == '__main__':
    main()
