# Tennis Ball Tracker — OpenCV

[Engineering portfolio](https://taygenb.github.io/Portfolio/) · [LinkedIn](https://www.linkedin.com/in/taygen-burgess/)

A computer vision project by **Taygen Burgess** exploring real-time tennis ball detection and automated camera tracking using Python and OpenCV.

The long-term goal is to develop a motorised pan-and-tilt camera that follows the ball during a tennis rally from a single position beside the court. The current implementation detects a tennis ball in static images and includes a frame-by-frame video tracking prototype.

## Ball detection

The detection algorithm isolates the characteristic yellow-green colour of a tennis ball and estimates its position and apparent radius.

| 1. Original image | 2. HSV colour space |
| :---: | :---: |
| <img src="Examples/Original.png" alt="Original tennis ball image" width="400"> | <img src="Examples/HSV.png" alt="Image converted to HSV colour space" width="400"> |
| **3. Binary mask** | **4. Ball detection** |
| <img src="Examples/BinaryMask.png" alt="Binary mask showing pixels within the selected HSV range" width="400"> | <img src="Examples/Detection.png" alt="Detected tennis ball marked with an enclosing circle" width="400"> |

### Image processing pipeline

1. Load the input image using OpenCV.
2. Convert the image from BGR to HSV (hue, saturation and value).
3. Apply colour thresholding with `cv2.inRange()` to create a binary mask.
4. Identify external contours using `cv2.findContours()`.
5. Select the largest contour by area and calculate its minimum enclosing circle.
6. Mark the estimated ball centre and radius on the original image.

The current HSV threshold is:

| Channel | Lower bound | Upper bound |
| --- | ---: | ---: |
| Hue | 25 | 65 |
| Saturation | 80 | 255 |
| Value | 50 | 255 |

These values use OpenCV's HSV scale and may require adjustment under different lighting and background conditions.

## Getting started

**Requirements:** Python 3 and OpenCV, with a desktop environment capable of displaying OpenCV windows.

```bash
git clone https://github.com/TaygenB/TennisBallTracker-OpenCV.git
cd TennisBallTracker-OpenCV
python -m pip install opencv-python
python BallDetection.py
```

The sample image is loaded from `Images/sampleimage.jfif` relative to the script.

Press any key to close each set of image windows.

## Video tracking

`VideoTracking.py` imports the existing `BallDetection()` function and applies it to each frame. It displays the current ball centre in pixel coordinates, a trail of the last 30 frames and the binary mask. Missing detections break the trail.

```bash
# Default webcam
python VideoTracking.py

# External webcam (if camera index 0 is the built-in camera)
python VideoTracking.py 1

# Saved footage
python VideoTracking.py path/to/video.mp4
```

Press **Q** or **Escape** to stop. For a webcam, the script requests 1920 × 1080 at 30 FPS; the actual capture mode depends on the camera and driver.

This is a frame-by-frame colour detection baseline, not yet a predictive tracker. The prototype needs testing with actual webcam and tennis footage.

## Development roadmap

- [x] Static image loading and HSV-based ball detection
- [x] Binary mask, contour extraction and ball localisation
- [x] Webcam capture and frame-by-frame tracking implementation
- [ ] Validate live tracking using a Logitech C920 USB webcam
- [ ] Temporal tracking and filtering to reject false detections
- [ ] Motion prediction to compensate for processing and actuator latency
- [ ] Pan-and-tilt mechanism design and motor control
- [ ] Closed-loop camera tracking and on-court performance testing

## Engineering considerations

Colour thresholding provides a lightweight baseline, but similar-coloured objects, motion blur, changing illumination and occlusion can cause missed or incorrect detections. The largest contour is not necessarily the ball.

Future development will evaluate detection reliability, processing latency and camera tracking accuracy before progressing to a physical camera mount. The initial hardware platform will use an existing laptop and Logitech C920 webcam.

---
