import cv2 
import mediapipe as mp 
import time 

# Open the webcam
cap = cv2.VideoCapture(0)

#for detection and drawing hands
mpHands = mp.solutions.hands
hands = mpHands.Hands()
mpDraw = mp.solutions.drawing_utils

#for FPS
pTime = 0
cTime = 0

while True:
    success, img = cap.read()
    if not success:
        print("Failed to access webcam")
        break
    
    #to process the hand detection
    imgRGB = cv2.cvtColor(img , cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    #print(results.multi_hand_landmarks)

    if results.multi_hand_landmarks : 
        for handLms in results.multi_hand_landmarks : 
            for id , lm in enumerate(handLms.landmark) : 
                # print(id,lm)
                
                #height , width , channel of the image
                h , w , c  = img.shape

                #position
                cx , cy = int(lm.x * w) , int(lm.y * h)

                #printing the id with the pixel location
                print(id,cx,cy)

                #to detect the index finger top mark (or any id)              
                if id == 8 : 
                    cv2.circle(img , (cx,cy) , 15 , (255,255,255) , cv2.FILLED)            

            #this shows the lines and dots on the hand
            mpDraw.draw_landmarks(img , handLms , mpHands.HAND_CONNECTIONS)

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
