"""
araçların takibi: yolo kullanalım, trainig yapmayalım zaten yolo default olarak aracların tespitini yapabilliyor.



"""
from ultralytics import YOLO
import cv2
#veri seti incele

#yolo modeli yükle

model=YOLO("yolov8n.pt")
#video giriş kaynağı alalım
video_path="IMG_5269.MOV"
cap=cv2.VideoCapture(video_path) 

#çıkış videosunu yazma için ayar
width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) 
height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps=cap.get(cv2.CAP_PROP_FPS)
output=cv2.VideoWriter("output.avi", cv2.VideoWriter_fourcc(*"XVID"), fps, (width, height)) 
while cap.isOpened(): #video bitene kadar devam et, video=100 x kare
    success, frame=cap.read() #her kareyi oku
    if not success: #video bittiğinde döngüyü kır
        break
    #yolo ile track et
    results=model.track(
        frame, #görüntü
        conf=0.5, #güven eşiği 0-1 aralığında
        iou=0.5, #iou eşiği nesne kutularının birbirini ne kadar örtmesi gerektiği
        persist=True, #takip id lerinin aynı nesne için korunmasını sağlar
        tracker="bytetrack.yaml", #takip algoritması, bytetrack hızlı ve doğru sonuç verir
        classes=[2]
    )


    #kutuları ve id leri ekran üzerine çiz
    annotated_frame=results[0].plot() #yolo sonuçlarını çiz
    #sonuçları göster ve kaydet
    cv2.imshow("YOLO v8 Tracking", annotated_frame) #görüntüyü göste
    output.write(annotated_frame) #sonuçları video olarak kaydet
    if cv2.waitKey(1) & 0xFF == ord("q"): #q tuşuna basınca çık
        break
#kaynakları serbest bırak
cap.release() #videoyu serbest bırak
output.release() #video yazıcıyı serbest bırak
cv2.destroyAllWindows() #tüm pencereleri kapat