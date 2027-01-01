import argparse
from collections import deque

import cv2
from BallDetection import DetectBall, DrawDetection

import numpy as np

REAR_CAM = 0
FRONT_CAM = 1
VIDEO_FILE = "Images/test.mp4"
MOTION_SCALE = 0.3

def Main(source=REAR_CAM, use_roi=True, use_opencl=True):
    #OpenCL is optional; unsupported devices continue on the CPU.
    cv2.ocl.setUseOpenCL(bool(use_opencl and cv2.ocl.haveOpenCL()))
    if use_opencl and cv2.ocl.useOpenCL():
        print("OpenCL enabled for large detection regions.")
    #Open the webcam or a saved video
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            print("Could not open video source. Check the camera index or file path.")
            return

        #Request 720p at 30 FPS for webcam capture
        if isinstance(source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)

        #Store the most recent detected ball positions
        positions = deque(maxlen=30)
        last_position = None
        last_radius = None
        velocity = (0, 0)
        missed_frames = 0

        previous_gray = None
        previous_small = None
        confirmation_count = 0
        candidate_position = None

        while True:
            #Read the next frame
            ret, frame = cap.read()
            if not ret:
                print("Video ended or frame could not be read.")
                break

            predicted_position = None

            if last_position is not None:
                gap = missed_frames + 1

                predicted_position = (
                    last_position[0] + velocity[0] * gap,
                    last_position[1] + velocity[1] * gap
                )

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_small = cv2.resize(
                gray, None, fx=MOTION_SCALE, fy=MOTION_SCALE
            )
            motion_mask = GetMotionMask(previous_gray, gray, previous_small, gray_small)
            previous_gray = gray
            previous_small = gray_small
            search_radius = min(80 + missed_frames * 70, 270)
            #Reuse the existing ball detection algorithm
            binary_mask, position, radius = DetectInROI(
                frame, predicted_position, motion_mask, search_radius,
                last_radius=last_radius, use_roi=use_roi, use_opencl=use_opencl
            )

            #Confirm a moving candidate over three consecutive frames before tracking.
            if last_position is None:
                if position is not None and motion_mask is not None:
                    if candidate_position is not None and np.hypot(
                        position[0] - candidate_position[0],
                        position[1] - candidate_position[1]
                    ) <= 60:
                        confirmation_count += 1
                    else:
                        confirmation_count = 1

                    candidate_position = position

                    if confirmation_count < 3:
                        position = None
                    else:
                        confirmation_count = 0
                        candidate_position = None
                else:
                    confirmation_count = 0
                    candidate_position = None
                    position = None

            #Draw only accepted detections on the original capture frame.
            if last_position is None and position is None:
                h, w = frame.shape[:2]
                centre = (w // 2, h // 2)
                cv2.drawMarker(frame, centre, (250, 250, 250),
                               cv2.MARKER_CROSS, 40, 2)
            else:
                DrawDetection(frame, position, radius)

            # Update position and velocity
            if position is not None:

                if last_position is not None:
                    gap = missed_frames + 1

                    velocity = (
                        (position[0] - last_position[0]) / gap,
                        (position[1] - last_position[1]) / gap
                    )

                last_position = position
                last_radius = radius
                missed_frames = 0

            else:
                #Only count misses after a track has been established.
                if last_position is not None:
                    missed_frames += 1

                if missed_frames >= 12:
                    last_position = None
                    last_radius = None
                    velocity = (0, 0)
                    missed_frames = 0
                    confirmation_count = 0
                    candidate_position = None

            positions.append(position)

            #Draw the recent trajectory without joining missed detections
            for previous, current in zip(positions, list(positions)[1:]):
                if previous is not None and current is not None:
                    cv2.line(frame, previous, current, (0, 255, 255), 2)

            #Display the current position when the ball is detected
            if position is not None:
                bx, by = position
                cv2.drawMarker(frame, position, (0, 0, 255), cv2.MARKER_CROSS, 8, 2)
                status = f"Ball position: ({bx}, {by}) px"
            else:
                status = "Ball not detected"

            cv2.putText(frame, status, (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            if isinstance(source, str):
                scale = 0.5

                display_frame = cv2.resize(
                    frame, None, fx=scale, fy=scale,
                    interpolation=cv2.INTER_AREA
                )

                display_mask = cv2.resize(
                    binary_mask, None, fx=scale, fy=scale,
                    interpolation=cv2.INTER_NEAREST
                )

            else:
                display_frame = frame
                display_mask = binary_mask

            cv2.imshow("Tennis Ball Tracking", display_frame)
            cv2.imshow("Binary Mask", display_mask)

            #Press Q or Escape to stop tracking
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

def DetectInROI(frame, predicted_position, motion_mask, search_radius,
                last_radius=None, use_roi=True, use_opencl=True):
    #Keep camera alignment full-frame; crop only the ball detector.
    h, w = frame.shape[:2]

    def detect_full_frame():
        _, mask, position, radius = DetectBall(
            frame, video_tracking=True, predicted_position=predicted_position,
            motion_mask=motion_mask, search_radius=search_radius,
            use_opencl=use_opencl, include_hsv=False
        )
        return mask, position, radius

    if not use_roi or predicted_position is None:
        return detect_full_frame()

    px, py = predicted_position
    #Allow extra room for large nearby balls and morphology at crop edges.
    padding = max(30, (last_radius or 0) + 8)
    extent = search_radius + padding
    x1 = max(0, int(np.floor(px - extent)))
    y1 = max(0, int(np.floor(py - extent)))
    x2 = min(w, int(np.ceil(px + extent)))
    y2 = min(h, int(np.ceil(py + extent)))

    if x1 >= x2 or y1 >= y2 or (x1 == 0 and y1 == 0 and x2 == w and y2 == h):
        return detect_full_frame()

    roi = frame[y1:y2, x1:x2]
    roi_motion = None if motion_mask is None else motion_mask[y1:y2, x1:x2]
    local_prediction = (px - x1, py - y1)

    _, roi_mask, position, radius = DetectBall(
        roi, video_tracking=True, predicted_position=local_prediction,
        motion_mask=roi_motion, search_radius=search_radius,
        use_opencl=use_opencl, include_hsv=False
    )

    #Retry at full resolution if the ROI has no detection or the selected
    #contour may have been clipped by an artificial crop boundary.
    if position is None:
        binary_mask = np.zeros((h, w), dtype=np.uint8)
        binary_mask[y1:y2, x1:x2] = roi_mask

        return binary_mask, None, None

    bx, by = position
    edge_margin = radius + 3
    if ((x1 > 0 and bx < edge_margin)
            or (y1 > 0 and by < edge_margin)
            or (x2 < w and roi.shape[1] - bx <= edge_margin)
            or (y2 < h and roi.shape[0] - by <= edge_margin)):
        return detect_full_frame()

    binary_mask = np.zeros((h, w), dtype=np.uint8)
    binary_mask[y1:y2, x1:x2] = roi_mask
    return binary_mask, (bx + x1, by + y1), radius

def GetMotionMask(previous_gray, gray, previous_small=None, gray_small=None):

    if previous_gray is None:
        return None

    #Estimate camera motion at a smaller resolution to reduce processing cost.
    scale = MOTION_SCALE

    #Reuse the cached images; direct callers can still omit them.
    old = previous_small
    if old is None:
        old = cv2.resize(previous_gray, None, fx=scale, fy=scale)

    new = gray_small
    if new is None:
        new = cv2.resize(gray, None, fx=scale, fy=scale)

    points = cv2.goodFeaturesToTrack(
        old, 150, 0.01, 8
    )

    if points is None:
        return None

    new_points, status, _ = cv2.calcOpticalFlowPyrLK(
        old, new, points, None
    )

    if new_points is None or status is None:
        return None

    good_old = points[status.ravel() == 1]
    good_new = new_points[status.ravel() == 1]

    if len(good_old) < 12:
        return None

    matrix, inliers = cv2.estimateAffinePartial2D(
        good_old, good_new,
        method=cv2.RANSAC,
        ransacReprojThreshold=2
    )

    if matrix is None or inliers is None:
        return None

    if inliers.sum() < 12 or inliers.mean() < 0.55:
        return None

    matrix[:, 2] /= scale

    aligned = cv2.warpAffine(
        previous_gray,
        matrix,
        (gray.shape[1], gray.shape[0]),
        borderMode=cv2.BORDER_REPLICATE
    )

    difference = cv2.absdiff(gray, aligned)

    return difference > 18

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Track a tennis ball in video.")
    parser.add_argument("source", nargs="?", default=None,
                        help="Camera index (0, 1, ...) or path to a video file")
    parser.add_argument("--no-roi", action="store_true",
                        help="Process the full frame for comparison.")
    parser.add_argument("--no-opencl", action="store_true",
                        help="Disable OpenCL and use the CPU.")
    args = parser.parse_args()

    if args.source is not None:
        source = int(args.source) if args.source.isdecimal() else args.source
        Main(source, use_roi=not args.no_roi, use_opencl=not args.no_opencl)
    else:
        Main(use_roi=not args.no_roi, use_opencl=not args.no_opencl)
