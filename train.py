"""
eo sensor: kamera, trafik kuralları, traffik işaretlerinin taniması
otonom aracin en temel görevi cevreyi tanımak: işaretler (targik levhaları)

veri bulma, veriyi yükleme, training, testing
"""
from ultralytics import YOLO
 
#modeli seç yolov8n nano modeli 

model=YOLO("yolov8n.pt")
model.train(
    data="traffic-sign-detection/data.yaml", #yaml dosyasında veri yolları ve sınıf isimleri tanımlı
    epochs=2, #kaç epoch çalıştırılacak
    imgsz=640, #gorsel boyutu
    batch=16, # mini batch size donanıma bağlı ayarlanır
    name="traffic-sign-model", #modelin kaydedileceği klasör adı
    lr0=0.01, #başlangıç öğrenme hızı
    optimizer="SGD", 
    weight_decay=0.0005, #ağırlık çürümesi overfittingi önlemek için
    momentum=0.937, #momentum optimizasyonu için SGD momentumu
    patience=50, #erken durdurma için sabır süresi, doğrulama kaybı iyileşmezse eğitim durur
    workers=2, #veri yükleyici için işçi sayısı, CPU çekirdek sayısına göre ayarlanır
    device="cpu", #eğitim için cihaz, GPU varsa "cuda" kullanılır, yoksa "cpu"
    save=True, #eğitim sırasında en iyi modeli kaydet
    save_period=1, #modeli her epoch sonunda kaydet
    val=True, #doğrulama seti kullanarak doğrulama yap
    verbose=True, #eğitim sürecinde ayrıntılı çıktı göster

)   
"""
box_loss=0.1-0.3
cls_loss= 1 in altına düşmeli
dfl_loss=0.5-1 civarında olsa yeterli 






                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95)
                   all        219        260      0.866      0.617      0.792      0.618
                  hump         22         22      0.871      0.636      0.781      0.592
              no entry         30         34      0.791      0.559      0.611      0.471
         no overtaking         21         21          1      0.459      0.834      0.706
           no stopping         30         30      0.713        0.7       0.69      0.593
             no u turn         20         21      0.659       0.81      0.779      0.653
               parking         21         32       0.89      0.757       0.89      0.697
              roadwork         22         26      0.819      0.692      0.788      0.487
            roundabout         22         23          1       0.16      0.686      0.475
        speed limit 40         29         30      0.913      0.699      0.888      0.728
                  stop         20         21          1        0.7       0.97      0.783
"""
