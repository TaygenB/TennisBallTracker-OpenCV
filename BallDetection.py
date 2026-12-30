import cv2

def Main():
    #Load an image
    org_img = cv2.imread("images/sampleimage.jfif")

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

def BallDetection(org_img):
    #Convert BGR to HSV
    hsv_img = cv2.cvtColor(org_img, cv2.COLOR_BGR2HSV)
    #Create a binary mask for the tennis ball
    binary_mask = cv2.inRange(hsv_img, (25, 80, 50), (65, 255, 255))
    #Find contours in the binary mask
    blobs, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    #Draw circles around detected balls
    if blobs:
        (bx, by), brad = cv2.minEnclosingCircle(max(blobs, key=cv2.contourArea))
        cv2.circle(org_img, (int(bx), int(by)), int(brad), (255, 120, 0), 3)
    return org_img, hsv_img, binary_mask

Main()
