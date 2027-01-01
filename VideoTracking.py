import argparse
from collections import deque

import cv2
from BallDetection import BallDetection

import numpy as np

REAR_CAM = 0
FRONT_CAM = 1
VIDEO_FILE = "Images/test.mp4"
MOTION_SCALE = 0.3

def Main(source=VIDEO_FILE):
    #Open the webcam or a saved video
    cap = cv2.VideoCapture(source, cv2.CAP_MSMF)
    try:
        if not cap.isOpened():
            print("Could not open video source. Check the camera index or file path.")
            return

        #Request 720p at 30 FPS for webcam capture
        if isinstance(source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 60)

        #Store the most recent detected ball positions
        positions = deque(maxlen=30)
        last_position = None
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
            raw_frame = frame
            frame, _, binary_mask, position = BallDetection(
                frame.copy(),
                return_position=True,
                predicted_position=predicted_position,
                motion_mask=motion_mask,
                search_radius=search_radius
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

                if position is None:
                    #Do not display an unconfirmed candidate as a detected ball.
                    frame = raw_frame.copy()
                    h, w = frame.shape[:2]
                    centre = (w // 2, h // 2)
                    cv2.drawMarker(frame, centre, (250, 250, 250),
                                   cv2.MARKER_CROSS, 40, 2)

            # Update position and velocity
            if position is not None:

                if last_position is not None:
                    gap = missed_frames + 1

                    velocity = (
                        (position[0] - last_position[0]) / gap,
                        (position[1] - last_position[1]) / gap
                    )

                last_position = position
                missed_frames = 0

            else:
                #Only count misses after a track has been established.
                if last_position is not None:
                    missed_frames += 1

                if missed_frames >= 12:
                    last_position = None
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
    args = parser.parse_args()

    if args.source is not None:
        source = int(args.source) if args.source.isdecimal() else args.source
        Main(source)
    else:
        Main()
