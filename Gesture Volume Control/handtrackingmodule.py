import cv2 
import mediapipe as mp 
import time 

class handDetector() :

    def __init__(self, mode = False , maxHands = 2 , detectionConfidence = 0.5 , trackCon = 0.5) :
        self.mode = mode 
        self.maxHands = maxHands
        self.detectionConfidence = detectionConfidence
        self.trackCon = trackCon

        #for detection and drawing hands
        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionConfidence,
            min_tracking_confidence=self.trackCon
        )
        self.mpDraw = mp.solutions.drawing_utils

    def findHands(self , img , draw = True) : 

        imgRGB = cv2.cvtColor(img , cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)

        #print(results.multi_hand_landmarks)

        if self.results.multi_hand_landmarks : 
            for handLms in self.results.multi_hand_landmarks : 
                if draw : 
                    #this shows the lines and dots on the hand
                    self.mpDraw.draw_landmarks(img , handLms , self.mpHands.HAND_CONNECTIONS)

        #to return the image if we have drawn on it
        return img
    
    def findPosition(self , img, handNo = 0 , draw = True) : 
        
        lmList = []

        if self.results.multi_hand_landmarks :
            myHand = self.results.multi_hand_landmarks[handNo]
            
            for id , lm in enumerate(myHand.landmark) : 
                # print(id,lm)         
                
                #height , width , channel of the image
                h , w , c  = img.shape
                
                #position
                cx , cy = int(lm.x * w) , int(lm.y * h)
                
                #adding the id (location) into the list
                lmList.append([id,cx,cy])

                #to detect the index finger top mark (or any id)              
                if draw : 
                    cv2.circle(img , (cx,cy) , 5 , (255,0,255) , cv2.FILLED)
        
        return lmList

def main() : 
    # Open the webcam
    cap = cv2.VideoCapture(0)

    #for FPS
    pTime = 0
    cTime = 0

    #object of the main detection object
    detector = handDetector()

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


if __name__ == "__main__" : 
    main()