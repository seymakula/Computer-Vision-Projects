"""
zatürre sınıflandırma için transfer öğrenme uygulaması
 transfer learning model: densenet121


"""

#import libriaries
from tensorflow.keras.preprocessing.image import ImageDataGenerator #data augmentation
from tensorflow.keras.applications import DenseNet121 #önceden eğitilmiş model 
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout #model katmanları
from tensorflow.keras.models import Model #model oluşturma
from tensorflow.keras.optimizers import Adam #optimizasyon
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau #callbackler
import matplotlib.pyplot as plt #vizualization
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay #karisıklık matrisi ve görselleştirme
import os 

#load data and data augmentation and preprocessing

 


train_datagen=ImageDataGenerator(
    rescale=1/255.0, #piksel değerlerini 0-1 aralığına ölçeklendirme
    horizontal_flip=True, #yatay çevirme
     rotation_range=10, #10 derece döndürme
     brightness_range=[0.8,1.2], #parlaklık ayarı
     validation_split=0.1 #veri setinin %10'unu doğrulama için ayırma

)
test_datagen=ImageDataGenerator(
    rescale=1/255.0 #piksel değerlerini 0-1 aralığına ölçeklendirme
)
DATA_DIR="chest_xray"
IMG_SIZE=(224,224)
BATCH_SIZE=64
CLASS_MODE="binary" #ikili sınıflandırma için
train_gen=train_datagen.flow_from_directory(
    os.path.join(DATA_DIR,"train"), #eğitim verisinin bulunduğu klasör
    target_size=IMG_SIZE, #modelin beklediği input size
    batch_size=BATCH_SIZE,
    class_mode=CLASS_MODE, #ikili sınıflandırma (zaturre var/yok)
    subset="training", #eğitim verisi
    shuffle=True #veri karıştırma

)
val_gen=train_datagen.flow_from_directory(
    os.path.join(DATA_DIR,"train"), #doğrulama verisinin bulunduğu klasör
    target_size=IMG_SIZE, #modelin beklediği input size
    batch_size=BATCH_SIZE,
    class_mode=CLASS_MODE, #ikili sınıflandırma (zaturre var/yok)
    subset="validation", #doğrulama verisi
    shuffle=False #veri karıştırma

)
test_gen=test_datagen.flow_from_directory(
    os.path.join(DATA_DIR,"test"), #test verisinin bulunduğu klasör
    target_size=IMG_SIZE, #modelin beklediği input size
    batch_size=BATCH_SIZE,
    class_mode=CLASS_MODE, #ikili sınıflandırma (zaturre var/yok)
    shuffle=False, #veri karıştırma

)

#basic vizualization
class_names=list(train_gen.class_indices.keys()) #sinif isimleri [normal, zaturre]
images, labels=next(train_gen) #eğitim verisinden bir batch al
plt.figure(figsize=(10,4))
for i in range (4):
    ax=plt.subplot(1,4,i+1)
    ax.imshow(images[i]) #görüntüyü göster
    ax.set_title(class_names[int(labels[i])])
    ax.axis("off")
plt.tight_layout()
plt.show()
#transfer learning modelin tanımlanması :densenet121

base_model=DenseNet121(
    weights="imagenet",#önceden eğitilmiş ağırlıklar
    include_top=False,#son sınıflandırma katmanını dahil etme
    input_shape=(*IMG_SIZE,3) #input shape (224,224,3)

)
base_model.trainable=False #önceden eğitilmiş katmanları dondur yani base model train edilmeyecek
x=base_model.output #base modelin çıktısı
x=GlobalAveragePooling2D()(x) #global average pooling katmanı
x=Dense(128, activation="relu") (x)# 128 nöronlu dense katman
x=Dropout(0.5)(x) #dropout katmanı
pred= Dense(1, activation="sigmoid") (x) # 1 noronlu çıkış katmanı (ikili sınıflandırma için sigmoid aktivasyonu)
model=Model(inputs=base_model.input,outputs=pred) #modelin oluşturulması



#modelin derlenmesi ve callback ayarları 

model.compile(
    optimizer=Adam(learning_rate=1e-4),#optimizer
    loss="binary_crossentropy", #kayıp fonksiyonu
    metrics=["accuracy"] #değerlendirme metriği
)
callbacks=[
    EarlyStopping(monitor="val_loss",patience=3,restore_best_weights=True),#erken durdurma
    ReduceLROnPlateau(monitor="val_loss",factor=0.2,patience=2,min_lr=1e-6),#öğrenme oranını azaltma
    ModelCheckpoint("best_model.h5,",monitor="val_loss",save_best_only=True) #en iyi modeli kaydetme
]
print("Model Summary:")
print(model.summary())

#modelin eğitilmesi ve sonucların değerlendirilmesi 

history=model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=2,
    callbacks=callbacks,
    verbose=1 #eğitim sırasında ilerleme çubuğunu göster
)
pred_probs=model.predict(test_gen,verbose=1)
pred_labels= (pred_probs>0.5).astype(int).ravel()# olasılıklardan etiket üretme orn:>0.5 ise 1 değilse 0
true_labels=test_gen.classes #gerçek etiketler

cm=confusion_matrix(true_labels,pred_labels)
disp=ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=class_names)
plt.figure(figsize=(8,8))
disp.plot(cmap="Blues",colorbar=False)
plt.title("Test Set of Confusion Matrix")
plt.show()