from ultralytics import YOLO
import cv2
#modeli yukle 
model = YOLO("traffic-sign-model2/weights/best.pt")

#test edilecek görselin yüklenmesi
image_path="test3.jpg"
image=cv2.imread(image_path)
#image tahmini
results=model(image_path)[0]
print(results)

#kutu çizimi
for box in results.boxes:
    #koordinatları alma
    x1,y1,x2,y2=map(int,box.xyxy[0]) #köşe koordinatları
    cls_id=int(box.cls[0]) #sınıf id'si
    confidence=float(box.conf[0]) #güven skoru
    label=f"{model.names[cls_id]} conf:{confidence:.2f}" #detection lael
    #kutu çizimi
    cv2.rectangle(image,(x1,y1),(x2,y2),(0,255,0),2) #yeşil kutu
    #label çizimi
    cv2.putText(image,label,(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2) #label yazısı
cv2.imshow("prediction",image)
cv2.waitKey(0)
cv2.destroyAllWindows()

#kaydet
cv2.imwrite("test1_result.jpg",image)
