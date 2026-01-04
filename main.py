from ultralytics import YOLO
import cv2
 
#program By Ziaaaantrks (Fauzi Antariksa)

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(frame, max_det=3)
    annotade = results[0].plot()
    annotade = cv2.resize(annotade, (900, 600))

    cv2.imshow("Object Detcted By Ziaaaantrks", annotade)
    

    #Exit to press ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break


cap.release()
cv2.destroyAllWindows()
    