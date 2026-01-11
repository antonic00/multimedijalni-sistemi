## Writeup Template

### You use this file as a template for your writeup.

---

**Lane Finding Project**

The goals / steps of this project are the following:

* Compute the camera calibration matrix and distortion coefficients given a set of chessboard images.
* Apply a distortion correction to raw images.
* Use color transforms, gradients, etc., to create a thresholded binary image.
* Apply a perspective transform to rectify binary image ("birds-eye view").
* Detect lane pixels and fit to find the lane boundary.
* Determine the curvature of the lane and vehicle position with respect to center.
* Warp the detected lane boundaries back onto the original image.
* Output visual display of the lane boundaries and numerical estimation of lane curvature and vehicle position.

[//]: # (Image References)

[image1]: ./output_images/straight_lines1_output.jpg "Example Output (Straight Lines)"
[image2]: ./output_images/test1_output.jpg "Example Output (Test 1)"
[image3]: ./output_images/straight_lines2_output.jpg "Example Output (Straight Lines 2)"
[image4]: ./output_images/solidYellowCurve_output.jpg "Example Output (Yellow Curve)"
[image5]: ./output_images/whiteCarLaneSwitch_output.jpg "Example Output (Lane Switch)"
[image6]: ./output_images/challange00111_output.jpg "Example Output (Challenge Frame)"

---

### Writeup / README

#### 1. Provide a Writeup that includes all the rubric points and how you addressed each one.

You're reading it!

### Camera Calibration

#### 1. Briefly state how you computed the camera matrix and distortion coefficients. Provide an example of a distortion corrected calibration image.

The camera calibration is implemented in the `calibrate_camera()` function in `lane_finder.py`. The process:

1. Prepare "object points" representing the 3D coordinates of chessboard corners in the real world (assuming z=0)
2. Read all calibration images and convert to grayscale
3. Use `cv2.findChessboardCorners()` to detect the 9x6 internal corners of the chessboard
4. Collect corresponding image points and object points for all successful detections
5. Call `cv2.calibrateCamera()` to compute the camera matrix and distortion coefficients
6. Save calibration data to `calibration.pkl` for reuse

The `undistort()` function applies `cv2.undistort()` to correct images using the computed coefficients.

![Undistorted][image1]

### Pipeline (single images)

#### 1. Provide an example of a distortion-corrected image.

After camera calibration, the `undistort()` function is applied to each frame/image as the first step in the pipeline. The function uses `cv2.undistort()` with the pre-computed camera matrix and distortion coefficients to remove radial and tangential distortion.

![Road Transformed][image2]

#### 2. Describe how (and identify where in your code) you used color transforms, gradients or other methods to create a thresholded binary image.  Provide an example of a binary image result.

The `combined_threshold()` function in `lane_finder.py` combines multiple techniques:

**Gradient Thresholding:**
- `abs_sobel_thresh()`: Sobel operator in X and Y directions (thresh: 20-100)
- `mag_thresh()`: Gradient magnitude (thresh: 30-100)
- `dir_thresh()`: Gradient direction (thresh: 0.7-1.3 radians)

**Color Thresholding:**
- `hls_select()` with S channel (thresh: 170-255): Works well for both white and yellow lanes
- `hls_select()` with L channel (thresh: 200-255): Helps detect white lines (slightly relaxed to better capture dashed whites)
- **R channel threshold** (R >= 200): Helps detect bright white lane markings on asphalt
- `lab_select()` with B channel (thresh: 145-200): Excellent for yellow line detection
- `hsv_yellow_select()`: HSV-based yellow detection for robust performance across lighting conditions

**Additional Processing:**
- `_create_shadow_mask()`: Rejects shadow regions (low saturation + medium lightness) to avoid false edge detection
- `create_roi_mask()`: Applies a trapezoidal region of interest to exclude trees, sky, and guardrails

The final binary combines gradient results (X AND Y gradients OR magnitude AND direction) with color results (S OR L OR B OR R OR yellow channels), applies shadow rejection and ROI masking, then applies a light morphological close to connect dashed segments.

![Binary Example][image3]

#### 3. Describe how (and identify where in your code) you performed a perspective transform and provide an example of a transformed image.

The perspective transform is implemented in `get_perspective_transform_matrices()` and `warp_perspective()` in `lane_finder.py`.

Source points define a trapezoid on the road, and destination points define a rectangle for the bird's-eye view.

Important implementation detail: this repo contains both **1280x720** and **960x540** frames, so the source points are expressed as **ratios** and scaled by the current image size (instead of hard-coded pixels).

| Source Points (ratios) | Destination Points |
|:-------------:|:------------------:|
| width * 0.1953, height * 0.9861 | offset, height |
| width * 0.4609, height * 0.64   | offset, 0 |
| width * 0.5391, height * 0.64   | width - offset, 0 |
| width * 0.8125, height * 0.9861 | width - offset, height |

Where offset = width * 0.25

`cv2.getPerspectiveTransform()` computes the transform matrix M, and `cv2.warpPerspective()` applies it. The inverse matrix Minv is used later to unwarp the lane overlay.

![Warp Example][image4]

#### 4. Describe how (and identify where in your code) you identified lane-line pixels and fit their positions with a polynomial?

Lane pixel detection uses these steps in `lane_finder.py`:

**1. Histogram + Sliding Window Method** (`find_lane_pixels_histogram()`):
- Take histogram of bottom half to find lane base positions
- **Yellow-prioritized left lane detection**: Uses `yellow_warped` binary to find left lane base, avoiding guardrail/tree noise
- Use 9 sliding windows (margin scales with image width) moving upward
- Left lane windows collect pixels from yellow-only detection
- Right lane windows collect pixels from combined binary
- Recenter windows based on detected pixels (minimum 50 pixels)

To avoid locking onto an adjacent lane, the right lane base is searched near the expected lane width offset from the detected left base (instead of searching the entire right half).

**2. Prior Fit Search** (`find_lane_pixels_from_prior()`):
- Search within 100px margin of previous polynomial fit
- Used after initial detection for faster processing

**Polynomial Fitting** (`fit_polynomial()`):
- Fit 2nd order polynomial: `f(y) = Ay² + By + C` (y is the independent variable in bird's-eye view)
- Use **edge points** rather than the stripe center:
  - Left (yellow) lane: fit the **rightmost** pixels per y-slice (inner edge)
  - Right (white) lane: fit the **leftmost** pixels per y-slice (inner edge)
- Use a **2-pass refinement**: after the first histogram fit, re-select pixels around the fit with a tighter margin and refit to reduce noise.

**Fit Validation** (`_lane_fits_look_reasonable()`):
- Validates lane width consistency
- Checks polynomial curvature isn't too extreme (prevents wild S-curves)
- Allows slight overlap for sharp curves

To prevent "wrapping" near the horizon when pixels are sparse, polynomial evaluation is stabilized by switching to linear extrapolation above the highest y where lane pixels were detected.

The `Line` class maintains a running average of the last ~10 fits for smoothing and validates new fits against the previous average to reject outliers.

![Fit Visual][image5]

#### 5. Describe how (and identify where in your code) you calculated the radius of curvature of the lane and the position of the vehicle with respect to center.

**Curvature Calculation** (`calculate_curvature()`):

Using the formula for radius of curvature:
```
R = (1 + (2Ay + B)²)^(3/2) / |2A|
```

Conversion factors (pixels to meters, defined as constants):
- `YM_PER_PIX` = 30/720 m/pixel (vertical)
- `XM_PER_PIX` = 3.7/700 m/pixel (horizontal, ~3.7m lane width)

The polynomial is re-fit in world coordinates, then curvature is calculated at the bottom of the image (where the car is). Left and right curvatures are averaged.

**Vehicle Position** (`calculate_vehicle_position()`):

1. Calculate lane line x-positions at the bottom of the image
2. Lane center = (left_x + right_x) / 2
3. Image center = width / 2 (assumed camera is centered)
4. Offset = (image_center - lane_center) × XM_PER_PIX

Positive offset means the vehicle is right of center.

#### 6. Provide an example image of your result plotted back down onto the road such that the lane area is identified clearly.

The `draw_lane()` function creates the final visualization:

1. Create a blank image matching the warped binary size
2. Generate polygon points from left and right lane polynomials
3. Fill the polygon with green (lane area)
4. Draw orange/blue lines for left/right lane boundaries (thickness scales with resolution)
5. Warp the overlay back to original perspective using Minv
6. Blend with original image using `cv2.addWeighted()`

**Confidence-based filtering**: The lane overlay is only drawn when detection confidence exceeds 30% and fits look reasonable. This prevents showing obviously wrong results on difficult frames.

The `add_text_overlay()` function adds curvature and vehicle position text.

![Output][image6]

### Pipeline (video)

#### 1. Provide a link to your final video output.  Your pipeline should perform reasonably well on the entire project video (wobbly lines are ok but no catastrophic failures that would cause the car to drive off the road!).

The video processing pipeline is in `LaneFinder.process_video()`. It uses MoviePy to process each frame through `process_image()`. The `reset()` method clears per-video state so videos of different resolutions don't reuse a mismatched perspective transform.

Output videos are saved to `output_videos/` directory:
- [project_video01_output.mp4](./output_videos/project_video01_output.mp4)
- [project_video02_output.mp4](./output_videos/project_video02_output.mp4)
- [project_video03_output.mp4](./output_videos/project_video03_output.mp4)
- [challenge01_output.mp4](./output_videos/challenge01_output.mp4)
- [challenge02_output.mp4](./output_videos/challenge02_output.mp4)
- [challenge03_output.mp4](./output_videos/challenge03_output.mp4)

The `Line` class provides frame-to-frame smoothing by averaging the last 10 polynomial fits (configurable via `LINE_HISTORY_FRAMES`) and rejecting outliers that differ too much from the running average (controlled by `MAX_FIT_DIFF`).

### Discussion

#### 1. Briefly discuss any problems / issues you faced in your implementation of this project.  Where will your pipeline likely fail?  What could you do to make it more robust?

**Challenges Addressed:**
- **Varying lighting:** Combined multiple color spaces (HLS, LAB, HSV) to detect lanes in shadows and bright areas
- **Shadow rejection:** Added `_create_shadow_mask()` to filter out tree/building shadows that create false edges
- **Yellow vs white lines:** LAB B-channel and HSV yellow detection target yellow; L/R thresholds help with white; fitting uses **inner edges** to avoid "center-of-stripe" bias on thick yellow lines
- **Guardrail/tree noise:** Yellow-only detection for left lane initialization avoids confusion with roadside objects
- **Frame-to-frame stability:** Line class averages 10 frames and rejects outliers
- **Mixed resolutions:** Some videos are 960x540 while others are 1280x720; perspective transform is ratio-based and reset per video/frame size
- **Confidence-based filtering:** Lane overlay is hidden when detection confidence is too low, preventing obviously wrong visualizations

**Where the Pipeline May Fail:**
- **Extreme curves (challenge03):** The perspective transform assumes relatively gentle curves; hairpin turns break this assumption
- **Poor visibility:** Dirty windshield, fog, rain, or frames where the dashboard is visible
- **Poor lane markings:** Faded or missing lane markings will cause detection failures
- **Night driving:** Current thresholds are optimized for daylight
- **Construction zones:** Orange cones/barriers may be detected as lanes

**Potential Improvements:**
1. **Deep learning:** Use CNN/transformer models for lane segmentation (e.g., LaneNet, YOLO-lane) - more robust to noise and challenging conditions
2. **Adaptive thresholding:** Adjust parameters based on image histogram/lighting conditions
3. **Dynamic perspective transform:** Adjust source points based on detected lane curvature
4. **Kalman filtering:** More sophisticated tracking for smoother predictions and better outlier handling
5. **Multi-lane detection:** Extend to detect adjacent lanes for highway lane-change assistance
6. **Semantic segmentation:** Distinguish between road, lane markings, vehicles, and obstacles
7. **Sensor fusion:** Combine camera with LIDAR/radar for more robust detection