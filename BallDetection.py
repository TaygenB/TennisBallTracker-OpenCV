import cv2
from pathlib import Path
import numpy as np

h_lower = 28
s_lower = 100
v_lower = 50

h_upper = 65
s_upper = 255
v_upper = 255

HSV_LOWER = np.array([h_lower, s_lower, v_lower])
HSV_UPPER = np.array([h_upper, s_upper, v_upper])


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

def BallDetection(org_img, return_position=False):
    #Optionally return the ball centre for video tracking

    #Blur image to reduce noise
    blur_img = cv2.GaussianBlur(org_img, (7, 7), 0)
    #Convert BGR to HSV
    hsv_img = cv2.cvtColor(blur_img, cv2.COLOR_BGR2HSV)
    #Create a binary mask for the tennis ball
    binary_mask = cv2.inRange(hsv_img, HSV_LOWER, HSV_UPPER)
    #Apply morphological operations to clean up the mask
    kernel = np.ones((5, 5), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
    #Find contours in the binary mask
    blobs, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    #Filter blobs for minimum size and circularity
    valid_balls = []
    for cnt in blobs:
        area = cv2.contourArea(cnt)
        if area < 300:  #Ignore tiny noise speckles
            continue
        
        peri = cv2.arcLength(cnt, True)
        if peri > 0:
            circularity = 4 * np.pi * (area / (peri * peri))
            if circularity > 0.70:  #1.0 = perfect circle; 0.70 handles slight motion blur/shadows
                valid_balls.append(cnt)

    # Draw circles around detected balls
    ball_position = None
    if valid_balls:
        largest_ball = max(valid_balls, key=cv2.contourArea)
        (bx, by), brad = cv2.minEnclosingCircle(largest_ball)
        if brad > 10:  #Optional minimum radius guard
            ball_position = (int(bx), int(by))
            cv2.circle(org_img, ball_position, int(brad), (255, 120, 0), 3)

    if return_position:
        return org_img, hsv_img, binary_mask, ball_position
    return org_img, hsv_img, binary_mask

if __name__ == "__main__":
    Main()
