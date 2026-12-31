# Tennis Ball Tracker — OpenCV

A computer vision project by **Taygen Burgess** exploring tennis ball detection and tracking using Python and OpenCV. The long-term goal is to develop a motorised pan-and-tilt camera that can follow a tennis ball from a single position beside the court.

[Engineering portfolio](https://taygenb.github.io/Portfolio/) · [LinkedIn](https://www.linkedin.com/in/taygen-burgess/)

## Ball detection

The detector isolates the yellow-green colour of a tennis ball and estimates its centre and apparent radius.

| Original image | HSV colour space |
| :---: | :---: |
| <img src="Examples/Original.png" alt="Original tennis ball image" width="400"> | <img src="Examples/HSV.png" alt="HSV colour conversion" width="400"> |
| **Binary mask** | **Detected ball** |
| <img src="Examples/BinaryMask.png" alt="Colour-thresholded mask" width="400"> | <img src="Examples/Detection.png" alt="Estimated ball position and radius" width="400"> |

### Detection pipeline

1. Convert the input image from BGR to HSV.
2. Isolate the ball's colour with `cv2.inRange()`.
3. Extract external contours.
4. Select the largest contour and calculate its minimum enclosing circle.
5. Display the detected ball centre and radius.

| HSV channel | Lower | Upper |
| --- | ---: | ---: |
| Hue | 25 | 65 |
| Saturation | 80 | 255 |
| Value | 50 | 255 |

The limits use OpenCV's HSV scale and can be adjusted in `BallDetection.py`.

## Video tracking

`VideoTracking.py` imports the shared `BallDetection()` function and processes each frame from a webcam or video file. It displays the current position in pixels, a recent 30-frame trajectory and the binary mask. Missed detections break the trajectory.

Install OpenCV:

```bash
python -m pip install opencv-python
```

Run the included sample image:

```bash
python BallDetection.py
```

Run a webcam or your own prerecorded video:

```bash
python VideoTracking.py 0
python VideoTracking.py 1
python VideoTracking.py "path/to/video.mp4"
```

Camera numbering depends on the device. Press **Q** or **Esc** to stop video tracking. The script requests 1920 × 1080 at 30 FPS for a webcam; the actual capture mode depends on the device.

## Repository structure

| File or folder | Purpose |
| --- | --- |
| `BallDetection.py` | Colour segmentation, contour detection and still-image demonstration |
| `VideoTracking.py` | Frame-by-frame video processing |
| `Images/` | Sample input image |
| `Examples/` | Detection pipeline illustrations |

## Development roadmap

- [x] Static-image ball detection
- [x] HSV segmentation and contour-based localisation
- [x] Webcam and prerecorded video processing
- [ ] Improve noise rejection and temporal tracking
- [ ] Validate tracking on full tennis rallies
- [ ] Evaluate accuracy and processing latency
- [ ] Design the motorised pan-and-tilt mechanism
- [ ] Integrate camera feedback and closed-loop motor control

This is an initial colour-based prototype. Similar-coloured objects, changing light, motion blur and occlusion can cause incorrect or missed detections. It does not yet implement predictive tracking or automated camera control.
