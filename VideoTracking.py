import argparse
from collections import deque

import cv2
from BallDetection import BallDetection

REAR_CAM = 0
FRONT_CAM = 1
VIDEO_FILE = "Images/test.mp4"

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
            
            #Reuse the existing ball detection algorithm
            frame, _, binary_mask, position = BallDetection(
                frame, return_position=True, predicted_position=predicted_position
            )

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
                missed_frames += 1

                if missed_frames >= 5:
                    last_position = None
                    velocity = (0, 0)
                    missed_frames = 0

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
