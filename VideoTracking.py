import argparse
from collections import deque

import cv2
from BallDetection import BallDetection


def Main(source=0):
    #Open the webcam or a saved video
    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            print("Could not open video source. Check the camera index or file path.")
            return

        #Request 1080p at 30 FPS for webcam capture
        if isinstance(source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            cap.set(cv2.CAP_PROP_FPS, 30)

        #Store the most recent detected ball positions
        positions = deque(maxlen=30)

        while True:
            #Read the next frame
            ret, frame = cap.read()
            if not ret:
                print("Video ended or frame could not be read.")
                break

            #Reuse the existing ball detection algorithm
            frame, _, binary_mask, position = BallDetection(
                frame, return_position=True
            )
            positions.append(position)

            #Draw the recent trajectory without joining missed detections
            for previous, current in zip(positions, list(positions)[1:]):
                if previous is not None and current is not None:
                    cv2.line(frame, previous, current, (0, 255, 255), 2)

            #Display the current position when the ball is detected
            if position is not None:
                bx, by = position
                cv2.circle(frame, position, 4, (0, 0, 255), -1)
                status = f"Ball position: ({bx}, {by}) px"
            else:
                status = "Ball not detected"

            cv2.putText(frame, status, (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow("Tennis Ball Tracking", frame)
            cv2.imshow("Binary Mask", binary_mask)

            #Press Q or Escape to stop tracking
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Track a tennis ball in video.")
    parser.add_argument("source", nargs="?", default="0",
                        help="Camera index (0, 1, ...) or path to a video file")
    args = parser.parse_args()
    source = int(args.source) if args.source.isdecimal() else args.source
    Main(source)
