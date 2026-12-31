# Tennis Ball Tracker — OpenCV

A computer vision project by **Taygen Burgess** exploring tennis ball detection and tracking using Python and OpenCV. The long-term goal is to develop a motorised pan-and-tilt camera that can follow a tennis ball from a single position beside the court.

[Engineering portfolio](https://taygenb.github.io/Portfolio/) · [LinkedIn](https://www.linkedin.com/in/taygen-burgess/)

## Ball detection

The detector isolates the yellow-green colour of a tennis ball and estimates its centre and apparent radius. The images below illustrate the original detection pipeline.

| Original image | HSV colour space |
| :---: | :---: |
| <img src="Examples/Original.png" alt="Original tennis ball image" width="400"> | <img src="Examples/HSV.png" alt="HSV colour conversion" width="400"> |
| **Binary mask** | **Detected ball** |
| <img src="Examples/BinaryMask.png" alt="Colour-thresholded mask" width="400"> | <img src="Examples/Detection.png" alt="Estimated ball position and radius" width="400"> |

### Detection pipeline

1. Apply a 5 × 5 Gaussian blur to reduce image noise.
2. Convert the blurred image from BGR to HSV and isolate the ball's colour with `cv2.inRange()`.
3. Clean the binary mask using morphological opening (7 × 7 kernel) and closing (15 × 15 kernel).
4. Extract external contours and filter candidates by area, circularity, enclosing-circle fill ratio and radius.
5. Select the largest qualifying contour and calculate its minimum enclosing circle.
6. Display the detected centre, radius and alignment relative to the centre of the frame.

| HSV channel | Lower | Upper |
| --- | ---: | ---: |
| Hue | 28 | 65 |
| Saturation | 100 | 255 |
| Value | 50 | 255 |

The limits use OpenCV's HSV scale and can be adjusted in `BallDetection.py`.

### Contour filtering

| Criterion | Current threshold |
| --- | ---: |
| Contour area | ≥ 500 px² |
| Circularity (4π × area / perimeter²) | > 0.68 |
| Enclosing-circle fill ratio | > 0.65 |
| Enclosing-circle radius | > 16 px |

These criteria are intended to reject small speckles and irregular colour matches. They are tuning parameters, not validated universal limits; small or distant balls may also be rejected.

### Camera alignment feedback

The detector calculates the horizontal and vertical pixel error between the detected ball centre and the image centre. Positive horizontal error is to the right, and positive vertical error is upwards. The overlay shows a line from the central crosshair to the ball, and the crosshair turns green when the distance is less than 100 pixels; otherwise it remains white.

This provides a visual indication of image-plane alignment and a starting point for a future pan-and-tilt feedback controller. The offsets are currently calculated internally; motor control is not implemented.

## Video tracking

`VideoTracking.py` imports the shared `BallDetection()` function and processes each frame from a webcam or video file. It displays the current position in pixels, a recent 30-frame trajectory and the binary mask. Missed detections break the trajectory.

Install OpenCV and NumPy:

```bash
python -m pip install opencv-python numpy
```

Run the included sample image:

```bash
python BallDetection.py
```

Run a webcam or your own prerecorded video:

```bash
python VideoTracking.py 0
python VideoTracking.py 1
python VideoTracking.py "Images/Test.mp4"
python VideoTracking.py "path/to/video.mp4"
```

The current script uses Windows Media Foundation (MSMF). Camera numbering depends on the device and video files must be supported by the capture backend. Press **Q** or **Esc** to stop video tracking. The script requests 1280 × 720 at 60 FPS for a webcam; the actual capture mode depends on the device.

## Repository structure

| File or folder | Purpose |
| --- | --- |
| `BallDetection.py` | Colour segmentation, contour detection and still-image demonstration |
| `VideoTracking.py` | Frame-by-frame video processing |
| `Images/` | Sample input image and test footage |
| `Examples/` | Detection pipeline illustrations |

## Development roadmap

- [x] Static-image ball detection
- [x] HSV segmentation and contour-based localisation
- [x] Webcam and prerecorded video processing
- [x] Morphological noise filtering and geometric candidate rejection
- [x] Image-centre error calculation and alignment indicator
- [ ] Improve small-ball detection and implement temporal tracking
- [ ] Validate tracking on full tennis rallies
- [ ] Evaluate accuracy and processing latency
- [ ] Design the motorised pan-and-tilt mechanism
- [ ] Integrate camera feedback and closed-loop motor control

This is an initial colour-based prototype. Similar-coloured objects, changing light, motion blur and occlusion can cause incorrect or missed detections. It does not yet implement predictive tracking or automated camera control.
