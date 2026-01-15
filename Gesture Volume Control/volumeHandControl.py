import cv2
import time
import numpy as np
import math
import handtrackingmodule as htm
from ctypes import cast , POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities , IAudioEndpointVolume

#set the width and the height of the camera 
wCam , hCam = 800 , 640

cap = cv2.VideoCapture(0)
#setting up the camera with the desired h x w
cap.set(3,wCam)
cap.set(4,hCam)

#for FPS
pTime = 0
cTime = 0

#object from the module
detector = htm.handDetector(detectionConfidence=0.7)

#using the pycaw library
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_,CLSCTX_ALL,None)
volume = cast(interface, POINTER(IAudioEndpointVolume))
volRange = volume.GetVolumeRange()
volume.SetMasterVolumeLevel(0 , None)
minVol = volRange[0]
maxVol = volRange[1]

# Calibration Function
#Calibration
def calibrate():
    min_vals = []
    max_vals = []

    while True:
        success, img = cap.read()
        img = detector.findHands(img)
        lmList = detector.findPosition(img)

        if len(lmList) != 0:
            x1, y1 = lmList[4][1], lmList[4][2]
            x2, y2 = lmList[8][1], lmList[8][2]
            length = math.hypot(x2 - x1, y2 - y1)

            cv2.putText(img, f'Current Length: {int(length)}', (10, 70),
                        cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
            cv2.putText(img, f'MIN Samples: {len(min_vals)}', (10, 110),
                        cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 255), 2)
            cv2.putText(img, f'MAX Samples: {len(max_vals)}', (10, 150),
                        cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 0), 2)
            cv2.putText(img, "Press 'm' for MIN, 'x' for MAX, 'c' to CONFIRM", (10, 200),
                        cv2.FONT_HERSHEY_PLAIN, 1.8, (255, 255, 255), 2)

            cv2.circle(img, (x1, y1), 10, (255, 0, 0), cv2.FILLED)
            cv2.circle(img, (x2, y2), 10, (255, 0, 0), cv2.FILLED)
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 0), 3)

        cv2.imshow("Calibration - Robust", img)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('m'):
            min_vals.append(length)
            cv2.putText(img, "Recorded MIN gesture!", (10, 250),
                        cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 255), 3)
            time.sleep(0.5)

        elif key == ord('x'):
            max_vals.append(length)
            cv2.putText(img, "Recorded MAX gesture!", (10, 250),
                        cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 0), 3)
            time.sleep(0.5)

        elif key == ord('c'):
            if len(min_vals) < 10 or len(max_vals) < 10:
                print("[WARNING] Please record at least 10 samples for both MIN and MAX gestures.")
                continue
            break

    # Use percentiles for robust calibration
    min_range = np.percentile(min_vals, 5)
    max_range = np.percentile(max_vals, 95)

    print(" ")
    print(f"[INFO] Calibration complete → min_range: {int(min_range)}, max_range: {int(max_range)}")

    cv2.destroyWindow("Calibration - Robust")
    return min_range, max_range

# Fetching calibration
min_range, max_range = calibrate()

# Initialize smoothing
alpha = 0.2
smoothed_length = 0

while True : 
    success, img = cap.read()
    if not success:
        print("Failed to access webcam")
        break
    
    #to find the hand using the object 
    img = detector.findHands(img)    

    #to get the position
    lmList = detector.findPosition(img)
    if len(lmList) != 0 : 
        
        #print(lmList[4],lmList[8])

        #to take the coordinates of the required point
        x1 , y1 = lmList[4][1] , lmList[4][2] 
        x2 , y2 = lmList[8][1] , lmList[8][2]

        #center of the line 
        cx , cy = (x1+x2)//2 , (y1+y2)//2

        #to create circle around the required finger
        cv2.circle(img , (x1,y1) , 10 , (255,0,0) , cv2.FILLED)
        cv2.circle(img , (x2,y2) , 10 , (255,0,0) , cv2.FILLED)

        #to create line between the two finger
        cv2.line(img, (x1,y1) , (x2,y2) , (255,0,0) , 3)

        #to create circle around the required finger
        cv2.circle(img , (cx,cy) , 10 , (255,0,0) , cv2.FILLED)

        #to find the length of the line
        length = math.hypot(x2 - x1 , y2 - y1)
        #print(length)

        # Apply exponential smoothing
        smoothed_length = alpha * length + (1 - alpha) * smoothed_length

        # Clip to avoid out-of-bound errors
        smoothed_length = np.clip(smoothed_length, min_range, max_range)

        # Map to volume range
        vol = np.interp(smoothed_length, [min_range, max_range], [minVol, maxVol])
        volume.SetMasterVolumeLevel(vol, None)

        print(f"Length: {int(smoothed_length)} | Volume Level: {vol:.2f}")

        #to detect and alert the minimum
        if length <= min_range : 
            cv2.circle(img , (cx,cy) , 10 , (0, 165, 255) , cv2.FILLED)
        #to detect and alert the maximum
        if length >= max_range : 
            cv2.circle(img , (cx,cy) , 10 , (0, 255, 255) , cv2.FILLED)

    #calculate the fps
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime

    #display the fps on the screen rather on the console
    cv2.putText(img , f'FPS : {int(fps)}' , (10,70) , cv2.FONT_HERSHEY_PLAIN , 3 , (255,0,0) , 3 )

    # Show the video frame
    cv2.imshow("Control the Volume", img)

    # Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close windows
cap.release()
cv2.destroyAllWindows()