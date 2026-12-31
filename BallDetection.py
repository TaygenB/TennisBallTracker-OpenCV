import cv2
from pathlib import Path
import numpy as np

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
    binary_mask = cv2.inRange(hsv_img, (28, 80, 50), (65, 255, 255))
    #Apply morphological operations to clean up the mask
    kernel = np.ones((5, 5), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
    #Find contours in the binary mask
    blobs, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    #Draw circles around detected balls
    ball_position = None
    if blobs:
        (bx, by), brad = cv2.minEnclosingCircle(max(blobs, key=cv2.contourArea))
        ball_position = (int(bx), int(by))
        cv2.circle(org_img, ball_position, int(brad), (255, 120, 0), 3)
    if return_position:
        return org_img, hsv_img, binary_mask, ball_position
    return org_img, hsv_img, binary_mask

if __name__ == "__main__":
    Main()
