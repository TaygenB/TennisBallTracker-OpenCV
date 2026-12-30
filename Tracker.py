import cv2

#Load an image
img = cv2.imread("images/sampleimage.jfif")

if img is None:
    print("Could not load image. Check the file path.")
else:
    cv2.imshow("OpenCV Test", img)
    cv2.waitKey(0)  #Press any key to close
    cv2.destroyAllWindows()
