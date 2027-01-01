# Tennis Ball Tracker — OpenCV

A computer vision project by **Taygen Burgess** investigating tennis ball detection and predictive tracking using Python and OpenCV. The long-term goal is a motorised pan-and-tilt camera that can follow a ball from a single position beside a tennis court.

The current prototype uses classical computer vision, without a trained neural network. It supports live camera and prerecorded video input, compensates for camera movement, and adapts its search region to the estimated trajectory of the ball.

[Engineering portfolio](https://taygenb.github.io/Portfolio/) · [LinkedIn](https://www.linkedin.com/in/taygen-burgess/)

## Video tracking

<p align="center">
  <img src="Examples/TrackingExample.png" alt="Tennis ball tracking example with detection and trajectory overlay" width="850">
</p>

The tracker displays the detected ball centre in pixels, a recent 30-frame trajectory and a binary segmentation mask. The alignment indicator shows the horizontal and vertical offset from the image centre. Missed detections are not connected by the trajectory.

### Method

1. **Camera motion compensation:** Estimate the movement of the background between consecutive grayscale frames using sparse Lucas–Kanade optical flow. Fit a partial affine transformation with RANSAC, align the previous frame to the current frame and threshold the absolute image difference.
2. **Predictive tracking:** Estimate image-plane velocity from the most recent accepted ball positions and predict the centre in the next frame, accounting for missed frames.
3. **Adaptive search region:** Detect across the full frame during initial acquisition. Once the ball is tracked, process a region around its predicted centre, with additional padding for the ball's apparent radius. The region expands after missed detections.
4. **Colour segmentation and candidate filtering:** Isolate yellow-green pixels, extract contours and evaluate their geometry, residual motion and proximity to the prediction.
5. **Track confirmation:** Require three consecutive, spatially consistent moving detections before establishing a new track. Once established, allow lower motion and more permissive geometry near the predicted position so a slowing or partially obscured ball can remain detected.
6. **Reacquisition:** Keep the tracking state for up to 12 consecutive missed frames. Then reset the prediction and resume full-frame acquisition. No predicted positions are reported as observed detections.

### Prediction and acquisition

Velocity is estimated in pixels per frame. The gap is the number of missed frames plus one. The prediction is:

```text
predicted_position = last_position + velocity * gap
search_radius = min(80 + 70 * missed_frames, 270)
```

The search region therefore expands from 80 pixels to a maximum radius of 270 pixels. Its padding is at least 30 pixels or the last detected radius plus eight pixels, whichever is greater. A cropped detection is translated back to full-frame coordinates before updating the trajectory. The binary mask is also reconstructed at full-frame dimensions, with black pixels outside the processed region.

A missed ROI detection is not immediately retried across the entire frame, avoiding redundant processing while the search region expands. A full-frame retry remains available when the selected contour may have been clipped by an artificial ROI boundary.

| Tracking parameter | Value |
| --- | ---: |
| Initial search radius | 80 px |
| Search expansion per missed frame | 70 px |
| Maximum search radius | 270 px |
| Acquisition confirmation | 3 consecutive frames |
| Maximum displacement between tentative detections | 60 px |
| Tracking reset | 12 consecutive missed frames |
| Trajectory history | 30 frames |

### Camera motion compensation

The grayscale images used for feature detection and optical flow are scaled to 30% of their original dimensions. Up to 150 background features are tracked using Lucas–Kanade, with RANSAC rejecting inconsistent feature matches. The estimated transformation is then applied to the full-resolution previous grayscale image.

The residual difference mask is used to reject stationary background features after camera alignment. If a reliable transformation cannot be calculated, the motion mask is unavailable and a new track cannot be confirmed until valid motion evidence returns.

This approach helps distinguish independent ball movement from movement caused by camera panning. Moving vegetation, parallax, abrupt camera rotation or insufficient background texture can still produce false motion.

## Ball detection

The images below illustrate the original still-image detection pipeline. They are retained as examples of the colour-segmentation approach.

| Original image | HSV colour space |
| :---: | :---: |
| <img src="Examples/Original.png" alt="Original tennis ball image" width="400"> | <img src="Examples/HSV.png" alt="HSV colour conversion" width="400"> |
| **Binary mask** | **Detected ball** |
| <img src="Examples/BinaryMask.png" alt="Colour-thresholded mask" width="400"> | <img src="Examples/Detection.png" alt="Estimated ball position and radius" width="400"> |

### Current segmentation pipeline

1. Apply a 3 × 3 Gaussian blur.
2. Convert the image from BGR to HSV.
3. Isolate yellow-green pixels with `cv2.inRange()`.
4. Apply morphological closing with a 3 × 3 kernel. Morphological opening has been removed to preserve small and distant ball contours.
5. Extract external contours and reject candidates that fail the size, geometry, motion or distance checks.
6. Rank valid candidates and estimate the centre and radius using a minimum enclosing circle.

| HSV channel | Lower | Upper |
| --- | ---: | ---: |
| Hue | 28 | 55 |
| Saturation | 70 | 255 |
| Value | 75 | 255 |

The lower saturation threshold was reduced to improve detection under varying lighting. These settings use OpenCV's HSV scale and can be adjusted in `BallDetection.py`.

### Candidate filtering

| Criterion | Initial video acquisition | Established tracking |
| --- | ---: | ---: |
| Contour area | ≥ 40 px² | ≥ 10 px² |
| Enclosing-circle radius | ≥ 4 px | ≥ 2 px |
| Circularity | > 0.30 | > 0.30, or > 0.20 near prediction |
| Enclosing-circle fill ratio | > 0.30 | > 0.30, or > 0.20 near prediction |
| Residual motion fraction | ≥ 0.30 | ≥ 0.15, with a near-prediction exception |

Circularity is calculated as four times pi times contour area divided by perimeter squared; fill ratio is contour area divided by the area of its enclosing circle. Geometry thresholds are relaxed within 30 pixels of the prediction. Low-motion candidates can remain eligible within 30 pixels when a track is established, allowing the ball to slow down or be held relatively still.

Candidates outside the search radius are rejected before the more expensive motion analysis. The still-image demonstration uses the smaller size thresholds without requiring temporal motion evidence.

### Candidate scoring

The detector selects the highest-scoring valid contour rather than simply choosing the largest.

| Score component | Initial acquisition with motion evidence | Established tracking |
| --- | ---: | ---: |
| Shape (60% circularity, 40% fill ratio) | 50% | 50% |
| Residual motion | 50% | 20% |
| Proximity to predicted position | 0% | 30% |

These are empirical tuning parameters, not validated universal thresholds. Similar-coloured moving objects can still be selected, and a ball that never moves may not be acquired during video tracking.

## Performance optimisations

- **Adaptive ROI:** Crop only the ball-detection stage after acquisition. Maintain camera motion estimation and alignment across the full frame, rather than compromising the context needed to estimate camera movement.
- **Cached grayscale images:** Resize each optical-flow input once and reuse the downscaled previous frame on the next iteration.
- **Reduced optical flow workload:** Use 30% resolution and up to 150 feature points.
- **Early candidate rejection:** Reject distant candidates before contour geometry and residual-motion analysis.
- **Separate detection and rendering:** Detect without modifying the source frame, then draw accepted results directly onto the capture frame. This removes unnecessary full-frame copies.
- **Optional OpenCL acceleration:** Use OpenCV's `UMat` interface for blur, HSV conversion, colour thresholding and morphological closing when an OpenCL runtime is available and the detection region is at least 76,800 pixels. Smaller regions use the CPU. Only the mask is retrieved for video contour analysis; the program falls back to CPU processing if OpenCL is unavailable or fails.
- **Display scaling:** Prerecorded video and mask previews are displayed at 50% scale, without reducing the resolution of the detector's input.

ROI and OpenCL can be disabled independently for comparison. Actual processing latency and hardware acceleration depend on the camera, device and OpenCV installation.

## Camera alignment feedback

The detector calculates the horizontal and vertical pixel error relative to the image centre. Positive horizontal error is to the right; positive vertical error is upward. The overlay shows the line from the centre crosshair to the detected ball. The crosshair turns green when the distance is less than 100 pixels, otherwise it remains white.

This provides image-plane feedback for a future closed-loop pan-and-tilt controller. The offsets are currently calculated internally; physical camera actuation, control tuning and world-space trajectory estimation are not implemented.

## Getting started

Install Python dependencies:

```bash
python -m pip install opencv-python numpy
```

Run the included sample image:

```bash
python BallDetection.py
```

Run the video tracker:

```bash
# Default camera (index 0), or select another camera
python VideoTracking.py
python VideoTracking.py 1

# Included test clip or another prerecorded video
python VideoTracking.py "Images/Test.mp4"
python VideoTracking.py "path/to/video.mp4"
```

Webcam capture uses the Windows DirectShow (DSHOW) backend for compatibility with camera devices; prerecorded video uses OpenCV's automatically selected backend. The script requests 1280 × 720 at 30 FPS for webcams; the actual negotiated mode and camera numbering depend on the device and its driver. Press **Q** or **Esc** to exit.

### Performance comparison options

```bash
# Both optimisations enabled (default)
python VideoTracking.py 0

# ROI with CPU-only segmentation
python VideoTracking.py 0 --no-opencl

# Full-frame detection with optional OpenCL
python VideoTracking.py 0 --no-roi

# Full-frame detection on CPU
python VideoTracking.py 0 --no-roi --no-opencl
```

The same options can be used with prerecorded videos. OpenCL is enabled when supported by the runtime; enabling it does not guarantee that every operation runs on a GPU or that processing is faster.

## Repository structure

| File or folder | Purpose |
| --- | --- |
| `BallDetection.py` | Colour segmentation, contour filtering and scoring, detection and rendering, still-image demonstration |
| `VideoTracking.py` | Video capture, motion compensation, prediction, track acquisition, adaptive ROI and trajectory visualisation |
| `Images/` | Sample image and test video (`Test.mp4`) |
| `Examples/` | Detection and video-tracking illustrations |

## Testing and limitations

The included test clip has been used for iterative regression testing of detector changes. A CPU-side smoke test of the implementation at commit `53ca512` processed all 476 frames of the clip without a processing error. It is a development example, not a labelled benchmark. The Surface webcam and GPU were not exercised in this test. Tracking accuracy, false-positive rate and real-time processing latency have not yet been comprehensively quantified.

Current limitations include:

- Changing illumination, camera exposure and white balance can alter the ball's colour; darker balls and similarly coloured grass or foliage may be difficult to separate.
- Small, blurred or partially occluded balls can fail contour filtering. A completely hidden ball cannot be observed.
- Linear velocity prediction is an approximation and can be inaccurate during impacts, bounces or rapid camera movements.
- Single-camera image-plane tracking alone does not provide metric 3D position or ball speed.
- Full-frame acquisition and fallback can require more processing time than a small ROI. Actual OpenCL acceleration on the target hardware requires separate validation.

## Development roadmap

- [x] Static-image ball detection and HSV segmentation
- [x] Webcam and prerecorded video processing
- [x] Geometric filtering, candidate scoring and small-ball improvements
- [x] Velocity-based tracking, confirmation and reacquisition
- [x] Optical-flow and RANSAC camera motion compensation
- [x] Adaptive ROI processing, grayscale caching and redundant-copy removal
- [x] Optional OpenCL segmentation with CPU fallback
- [x] Image-centre error calculation and alignment indicator
- [ ] Improve detection under outdoor lighting and against grass
- [ ] Validate tracking on full tennis rallies and quantify detection accuracy and processing latency
- [ ] Characterise camera exposure, white balance and motion blur; add reliable manual camera controls
- [ ] Design and integrate the motorised pan-and-tilt mechanism
- [ ] Implement and tune closed-loop camera control
