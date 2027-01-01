import cv2
from pathlib import Path
import numpy as np

h_lower = 28
s_lower = 70
v_lower = 75

h_upper = 55
s_upper = 255
v_upper = 255

HSV_LOWER = np.array([h_lower, s_lower, v_lower])
HSV_UPPER = np.array([h_upper, s_upper, v_upper])

CROSS_COLOUR = (250, 250, 250)  #White crosshair
KERNEL_CLOSE = np.ones((3, 3), np.uint8)
OPENCL_MIN_PIXELS = 320 * 240  #Small ROIs are usually cheaper on the CPU.

def Main():
    #Load an image for testing the ball detection algorithm.
    org_img = cv2.imread(str(Path(__file__).resolve().parent / "Images" / "sampleimage.jfif"))

    if org_img is None:
        print("Could not load image. Check the file path.")
    else:
        cv2.imshow("OpenCV Test", org_img)
        cv2.waitKey(0)  #Press any key to close
        cv2.destroyAllWindows()

        org_img, hsv_img, binary_mask = BallDetection(org_img)

        cv2.imshow("Original Image", org_img)
        cv2.imshow("HSV Image", hsv_img)
        cv2.imshow("Binary Mask", binary_mask)
        cv2.waitKey(0)  #Press any key to close
        cv2.destroyAllWindows()

def BallDetection(org_img, return_position=False, predicted_position=None, motion_mask=None, search_radius=80):
    #Keep the original annotated-image interface for still images and existing callers.
    hsv_img, binary_mask, ball_position, radius = DetectBall(
        org_img, return_position, predicted_position, motion_mask, search_radius
    )
    DrawDetection(org_img, ball_position, radius)
    if return_position:
        return org_img, hsv_img, binary_mask, ball_position
    return org_img, hsv_img, binary_mask

def SegmentBall(org_img, use_opencl=False, include_hsv=True):
    #Keep the blur, colour conversion, threshold and closing on one backend.
    def segment(image):
        blurred = cv2.GaussianBlur(image, (3, 3), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, HSV_LOWER, HSV_UPPER)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL_CLOSE)
        return hsv, mask

    if (use_opencl and cv2.ocl.useOpenCL()
            and org_img.shape[0] * org_img.shape[1] >= OPENCL_MIN_PIXELS):
        try:
            hsv, mask = segment(cv2.UMat(org_img))
            #Only download the binary mask for contour analysis in video mode.
            return (hsv.get() if include_hsv else None), mask.get()
        except cv2.error:
            #Disable OpenCL for this run if the device/runtime fails.
            cv2.ocl.setUseOpenCL(False)
            print("OpenCL processing failed; continuing on CPU.")

    hsv, mask = segment(org_img)
    return (hsv if include_hsv else None), mask

def DetectBall(org_img, video_tracking=False, predicted_position=None, motion_mask=None,
               search_radius=80, use_opencl=False, include_hsv=True):
    #Detect the ball without modifying the source frame.

    hsv_img, binary_mask = SegmentBall(org_img, use_opencl, include_hsv)
    #Find contours in the binary mask
    blobs, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    #Filter blobs for minimum size and circularity
    valid_balls = []

    #Require stronger evidence when first acquiring a ball in video.
    searching = video_tracking and predicted_position is None
    min_area = 40 if searching else 10
    min_radius = 4 if searching else 2
    min_motion = 0.30 if searching else 0.15

    for cnt in blobs:
        area = cv2.contourArea(cnt)
        peri = cv2.arcLength(cnt, True)

        if area < min_area or peri == 0:
            continue

        (bx, by), brad = cv2.minEnclosingCircle(cnt)

        if brad < min_radius:  #Ignore very small blobs
            continue

        #Reject distant candidates before shape and motion analysis.
        distance = 0
        if predicted_position is not None:
            distance = np.hypot(
                bx - predicted_position[0],
                by - predicted_position[1]
            )
            if distance > search_radius:
                continue

        circularity = 4 * np.pi * area / peri**2
        fill_ratio = area / (np.pi * brad**2)

        min_circularity = 0.3
        min_fill_ratio = 0.3

        if predicted_position is not None and distance < 30:
            min_circularity = 0.2
            min_fill_ratio = 0.2

        if circularity > min_circularity and fill_ratio > min_fill_ratio:

            motion_score = 0
            if motion_mask is not None:

                x, y, w, h = cv2.boundingRect(cnt)
                contour_mask = np.zeros((h, w), np.uint8)
                cv2.drawContours(
                    contour_mask,
                    [cnt - np.array([[[x, y]]])],
                    -1, 1, -1
                )

                region = motion_mask[y:y+h, x:x+w]
                motion_score = np.mean(
                    region[contour_mask != 0]
                )

                if motion_score < min_motion:

                    if predicted_position is None:
                        continue

                    if distance > 30: #Ignore blobs that are far from the predicted position
                        continue
            
            #Score candidates based on their geometry
            shape_score = 0.6 * circularity + 0.4 * fill_ratio

            proximity_score = 0

            if predicted_position is not None:
                proximity_score = 1 - distance / search_radius

            if searching and motion_mask is not None:
                score = 0.50 * shape_score + 0.50 * motion_score
            else:
                score = (
                    0.50 * shape_score
                    + 0.20 * motion_score
                    + 0.30 * proximity_score
                )

            valid_balls.append((score, cnt))

    ball_position = None
    radius = None
    if valid_balls:
        best_ball = max(valid_balls, key=lambda item: item[0])[1]
        (bx, by), brad = cv2.minEnclosingCircle(best_ball)
        ball_position = (int(bx), int(by))
        radius = int(brad)

    return hsv_img, binary_mask, ball_position, radius

def DrawDetection(org_img, ball_position, radius):
    #Draw overlays only after the caller has accepted the detection.
    h, w = org_img.shape[:2]
    cx, cy = w // 2, h // 2
    cross_size = 20
    cross_colour = CROSS_COLOUR

    if ball_position is not None:
        cv2.circle(org_img, ball_position, radius, (255, 120, 0), 3)

        #Draw line from center crosshair to ball center
        cv2.line(org_img, (cx, cy), ball_position, (0, 165, 255), 2)

        #Calculate pixel offsets (dx: +right/-left, dy: +up/-down from center)
        dx = ball_position[0] - cx
        dy = cy - ball_position[1]
        dist = int(np.hypot(dx, dy))

        if dist < 100:
            cross_colour = (0, 255, 0)  #Green crosshair when ball is close
        else:
            cross_colour = CROSS_COLOUR  #White crosshair

    #Draw the center crosshair
    cv2.line(org_img, (cx - cross_size, cy), (cx + cross_size, cy), cross_colour, 2)
    cv2.line(org_img, (cx, cy - cross_size), (cx, cy + cross_size), cross_colour, 2)
    cv2.circle(org_img, (cx, cy), 3, cross_colour, -1)

if __name__ == "__main__":
    Main()
