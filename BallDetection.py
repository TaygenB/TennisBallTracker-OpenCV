import cv2
from pathlib import Path
import numpy as np

h_lower = 30
s_lower = 110
v_lower = 75

h_upper = 55
s_upper = 255
v_upper = 255

HSV_LOWER = np.array([h_lower, s_lower, v_lower])
HSV_UPPER = np.array([h_upper, s_upper, v_upper])

CROSS_COLOUR = (250, 250, 250)  #White crosshair

def Main():
    #Load an image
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

def BallDetection(org_img, return_position=False, predicted_position=None):
    #Optionally return the ball centre for video tracking

    #Blur image to reduce noise
    blur_img = cv2.GaussianBlur(org_img, (3, 3), 0)
    #Convert BGR to HSV
    hsv_img = cv2.cvtColor(blur_img, cv2.COLOR_BGR2HSV)
    #Create a binary mask for the tennis ball
    binary_mask = cv2.inRange(hsv_img, HSV_LOWER, HSV_UPPER)
    #Apply morphological operations to clean up the mask
    kernel_open = np.ones((5, 5), np.uint8)
    kernel_close = np.ones((15, 15), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_open)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel_close)
    #Find contours in the binary mask
    blobs, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    #Filter blobs for minimum size and circularity
    valid_balls = []

    for cnt in blobs:
        area = cv2.contourArea(cnt)
        peri = cv2.arcLength(cnt, True)

        if area < 100 or peri == 0:
            continue

        (bx, by), brad = cv2.minEnclosingCircle(cnt)

        if brad < 6 and brad > 50:  #Ignore very small or very large blobs
            continue

        circularity = 4 * np.pi * area / peri**2
        fill_ratio = area / (np.pi * brad**2)

        if circularity > 0.60 and fill_ratio > 0.3:

            #Score candidates based on their geometry
            shape_score = 0.6 * circularity + 0.4 * fill_ratio
            if predicted_position is not None:
                distance = np.hypot(
                    bx - predicted_position[0],
                    by - predicted_position[1]
                )

                proximity_score = 1 / (1 + distance / 50)

                score = 0.4 * shape_score + 0.6 * proximity_score

            else:
                score = shape_score
            valid_balls.append((score, cnt))

    #Calculate frame center and draw crosshair
    h, w = org_img.shape[:2]
    cx, cy = w // 2, h // 2
    cross_size = 20
    cross_colour = CROSS_COLOUR

    #Draw circles around detected balls
    ball_position = None
    if valid_balls:
        best_ball = max(valid_balls, key=lambda item: item[0])[1]
        (bx, by), brad = cv2.minEnclosingCircle(best_ball)
        ball_position = (int(bx), int(by))
        cv2.circle(org_img, ball_position, int(brad), (255, 120, 0), 3)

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

    if return_position:
        return org_img, hsv_img, binary_mask, ball_position
    return org_img, hsv_img, binary_mask

if __name__ == "__main__":
    Main()
