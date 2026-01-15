import cv2 
import mediapipe as mp 
import time 
import handtrackingmodule as htm

# Open the webcam
cap = cv2.VideoCapture(0)

pTime = 0
cTime = 0

#object of the main detection object
detector = htm.handDetector()

while True:
    success, img = cap.read()
    if not success:
        print("Failed to access webcam")
        break
    
    #sending the image after the detection
    img = detector.findHands(img)

    #getting the list of the id
    lmList = detector.findPosition(img)
    
    #to get the index of the required index
    if len(lmList) != 0 :
        print(lmList[8])

    #calculate the fps
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime

    #display the fps on the screen rather on the console
    cv2.putText(img , str(int(fps)) , (10,70) , cv2.FONT_HERSHEY_PLAIN , 3 , (255,0,255) , 3 )

    # Show the video frame
    cv2.imshow("Webcam", img)

    # Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
# Release the camera and close windows
cap.release()
cv2.destroyAllWindows()