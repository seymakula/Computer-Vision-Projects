"""
flowers dataset:
               rgb: 224x224
CNN ile sınıflandırma modeli oluşturma ve problemi çözme
"""
#import libraries
from tensorflow_datasets import load #veri seti yükleme
from tensorflow.data import AUTOTUNE #veri seti optimizasyonu
from tensorflow.keras.models import Sequential 
from tensorflow.keras.layers import(
    Conv2D, #Convolutional layer
    MaxPooling2D, # max Pooling layer
    Flatten, # flatten layer çok boyutlu verşyi tek boyutlu hale getirir
    Dense, #tam bağlantılı katman
    Dropout #overfitting önleme katmanı ve rastgele nörleri devre dışı bırakır
)
from tensorflow.keras.optimizers import Adam #optimizer
from tensorflow.keras.callbacks import (
    EarlyStopping, #erken durdurma
    ModelCheckpoint, #model kontrolü
    ReduceLROnPlateau , #öğrenme oranını azaltma

)
import tensorflow as tf
import matplotlib.pyplot as plt #veri görselleştirme

#veri seti yükleme 
(ds_train,ds_val),des_info=load(
    "tf_flowers",
    split=["train[:80%]",#veri setinin %80'i eğitim için
           "train[80%:]"], #veri setinin %20'si test için
           as_supervised=True, #etiketli veri yükleme
           with_info=True #veri seti bilgisi ile birlikte yükleme
)

print(des_info.features) #veri seti hakkinda bilgi yazdirma
print("Number of classes:", des_info.features["label"].num_classes) #sınıf sayısını yazdırma


#örnek veri görselleştirme
#eğitim setinden rastgele 3 örnek alıp görselleştirme
fig=plt.figure(figsize=(10,5))
for i,(image,label) in enumerate(ds_train.take(3)):
    ax=fig.add_subplot(1,3,i+1) #1 satir 3 sütun, i+1. resim
    ax.imshow(image.numpy().astype("uint8")) #resmi gösterme
    ax.set_title(f"Label:{label.numpy()}") #etiketi başlık olarak ayarlama
    ax.axis("off")#eksenleri kapatma

plt.tight_layout()
plt.show()
#data augmentation + preprocessing 
IMG_SIZE=(180,180) #girdi boyutu
def preprocess_train(image,label):
    """
    resize, random flip, brightness, contrast, crop, normalize
    """
    image=tf.image.resize(image,IMG_SIZE) #boyutlandırma
    image=tf.image.random_flip_left_right(image) #rastgele yatay çevirme
    image=tf.image.random_brightness(image,max_delta=0.1) #parlaklık artırma
    image=tf.image.random_contrast(image,lower=0.9,upper=1.2) #kontrast artırma
    image=tf.image.random_crop(image,size=(160,160,3)) #rastgele kırpma
    image=tf.image.resize(image,IMG_SIZE) #tekrar boyutlandırma
    image=tf.cast(image,tf.float32)/255.0 #normalizasyon
    return image,label
def preprocess_val(image,label):
    """
    resize and normalize
    """
    image=tf.image.resize(image,IMG_SIZE) #boyutlandırma
    image=tf.cast(image,tf.float32)/255.0 #normalizasyon
    return image,label
#veri seti hazırlama
ds_train=(
    ds_train
    .map(preprocess_train,num_parallel_calls=AUTOTUNE) #ön işleme uygulama
    .shuffle(1000)  #karıştırma
    .batch(32)#batch boyutu
    .prefetch(AUTOTUNE) #veri setini önceden hazırlamak

)
ds_val=(
    ds_val
    .map(preprocess_val,num_parallel_calls=AUTOTUNE) #ön işlem 
    .batch(32)
    .prefetch(AUTOTUNE)

)

#CNN modeli oluşturma
model= Sequential([

    #feature extraction katmanları
    Conv2D(32,(3,3),activation="relu",input_shape=(*IMG_SIZE,3)),#ilk convolutional katman, 32 filtre 3x3 kernel, relu aktivasyon, 3 kanal(rgb)
    MaxPooling2D((2,2)), #ilk max pooling katmanı, 2x2 havuzlama

    Conv2D(64,(3,3),activation="relu"), #ikinci convolutional katman, 64 filtre 3x3 kernel, relu aktivasyon
    MaxPooling2D((2,2)), #ikinci max pooling katmanı, 2x2 havuzlama

    Conv2D(128,(3,3),activation="relu"), #üçüncü convolutional katman, 128 filtre 3x3 kernel, relu aktivasyon
    MaxPooling2D((2,2)), #üçüncü max pooling katmanı, 2x2 havuzlama

    #classification katmanları
    Flatten(), #veriyi tek boyuta indirgeme
    Dropout(0.5), #overfitting önleme için dropout
    Dense(des_info.features["label"].num_classes,activation="softmax") #çıkış katmanı, sınıf sayısı kadar nöron, softmax aktivasyon

])

#callbacks
callbacks=[
    #eğer val_loss 3 epoch boyunca iyileşmezse eğitimi durdur ve en iyi ağırlıkları geri yükle
    EarlyStopping(monitor="val_loss",patience=3,restore_best_weights=True), #erken durdurma

    #val loss  2 epoh boyunca iyileşmezse öğrenme oranını 0.2 kat azalt 
    ReduceLROnPlateau(monitor="val_loss",factor=0.2,patience=2,verbose=1,min_lr=1e-9), #öğrenme oranını azaltma

    # her epoh sonunda daha iyiyse kaydolur
    ModelCheckpoint("best_model.h5",save_best_only=True) #en iyi modeli kaydetme
]

#derleme
model.compile(
    optimizer=Adam(learning_rate=0.001), #adam optimizer learning rate 0.001
    loss="sparse_categorical_crossentropy", #kayıp fonksiyonu etiketler tamsayi olduğu için sparse kullan
    metrics=["accuracy"] #doğruluk metriği
)

print(model.summary()) #model özetini yazdırma

#training
history= model.fit(
    ds_train, #eğitim veri seti
    validation_data=ds_val, #doğrulama veri seti
    epochs=10, #epok sayısı
    callbacks=callbacks, #callbackler
    verbose=1 #eğitim sürecini gösterme
)

#model evolation

plt.figure(figsize=(12,5))

#dogruluk grafiği

plt.subplot(1,2,1)
plt.plot(history.history["accuracy"],label="train accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Model Accuracy")

#loss plot
plt.subplot(1,2,2)
plt.plot(history.history["loss"],label="train loss")
plt.plot(history.history["val_loss"],label="val loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Model Loss")
plt.legend()

plt.tight_layout()
plt.show()