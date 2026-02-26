"""
GAN(Generative Adversarial Network) fashion mnist veri seti ile moda ürünü tasarımı yapalım
 fashion mnist veri seti 28x28 boyutlarında 10 farklı sınıfa sahip 70.000 adet moda ürününden oluşur.



"""
#import libraries
import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import fashion_mnist
import os 
from tensorflow.keras.datasets import fashion_mnist

BUFFER_SIZE=60000 #veri setindeki örnek sayısı
BATCH_SIZE=128 #batch boyutu
NOISE_DIM=100 #gürültü vektörünün boyutu
IMG_SHAPE=(28, 28, 1) #görüntü boyutu
EPOCHS=2 #eğitim epoch sayısı
#load dataset
(train_images, _),(_, _)=fashion_mnist.load_data() #sadece görüntüleri kullanacağız, etiketlere ihtiyacımız yok
train_images= train_images.reshape(-1, 28, 28, 1).astype('float32') #şekillendir ve floata çevir
train_images=(train_images - 127.5) /127.5 #normalizasyon -1 ile 1 arasında değerler
train_dataset=tf.data.Dataset.from_tensor_slices(train_images).shuffle(BUFFER_SIZE).batch(BATCH_SIZE) #veri setini karıştır ve batchlere ayır


#genenator modeli tanımla :fake görüntüler üretecek 
def make_generator_model():
    model=tf.keras.Sequential( [ 
        layers.Dense(7*7*256, use_bias=False, input_shape=(NOISE_DIM,)), #gürültü vektörünü 7x7x256 boyutuna dönüştür
        layers.BatchNormalization(), #batch normalization katmanı, eğitim sürecini stabilize eder
        layers.LeakyReLU(), #leaky relu aktivasyon fonksiyonu, negatif değerler için küçük bir eğim sağlar
        layers.Reshape((7, 7, 256)), #7x7x256 boyutunda bir görüntü oluştur tek boyutlu vektör olarak girdi alır ve 7x7x256 boyutunda bir görüntü oluşturur

        layers.Conv2DTranspose(128, (5, 5), strides=(1, 1), padding='same', use_bias=False), #Conv2DTranspose katmanı, görüntüyü büyütür
        layers.BatchNormalization(),
        layers.LeakyReLU(),

        layers.Conv2DTranspose(64, (5, 5), strides=(2, 2), padding='same', use_bias=False), #son katman, 28x28x1 boyutunda bir görüntü oluşturur ve tanh aktivasyon fonksiyonu kullanır
        layers.BatchNormalization(),
        layers.LeakyReLU(),
        layers.Conv2DTranspose(1, (5, 5), strides=(2, 2), padding='same', use_bias=False, activation='tanh') #son katman, 28x28x1 boyutunda bir görüntü oluşturur ve tanh aktivasyon fonksiyonu kullanır ]
    ])
    return model

#discriminator modeli tanımla :gerçek ve sahte görüntüleri ayırt edecek
def make_discriminator_model():
    model=tf.keras.Sequential( [
        layers.Conv2D(64, (5,5), strides=(2, 2), padding='same', input_shape = IMG_SHAPE), #Conv2D katmanı, görüntüyü küçültür
        layers.LeakyReLU(), #leaky relu aktivasyon fonksiyonu
        layers.Dropout(0.3), #dropout katmanı, aşırı öğrenmeyi önler
        layers.Conv2D(128, (5,5), strides=(2, 2), padding='same'), #Conv2D katmanı, görüntüyü daha da küçültür
        layers.LeakyReLU(),
        layers.Dropout(0.3),
        layers.Flatten(), #görüntüyü tek boyutlu vektöre dönüştürür
        layers.Dense(1) #son katman, gerçek veya sahte olduğunu belirten tek bir çıktı verir
    ])
    return model
#discriminator=make_discriminator_model() #discriminator modelini oluştur
#kayıp loss function ve optimizers tanımla
cross_entropy=tf.keras.losses.BinaryCrossentropy() #binary crossentropy loss fonksiyonu, gerçek ve sahte görüntüleri ayırt etmek için kullanılır
def discriminator_loss(real_output, fake_output):
    real_loss=cross_entropy(tf.ones_like(real_output), real_output) #gerçek görüntüler için kayıp gerçek=1
    fake_loss=cross_entropy(tf.zeros_like(fake_output), fake_output) #sahte görüntüler için kayıp sahte=0
    return real_loss + fake_loss #toplam kayıp gerçek ve sahte kayıpların toplamı
def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output) #generatorun amacı sahte görüntüleri gerçek gibi göstermek, bu yüzden gerçek=1 olarak etiketlenir
generator=make_generator_model() #generator modelini oluştur
discriminator=make_discriminator_model() #discriminator modelini oluştur   
generator_optimizer=tf.keras.optimizers.Adam(1e-4) #generator için Adam optimizasyon algoritması
discriminator_optimizer=tf.keras.optimizers.Adam(1e-4) #discriminator için Adam optimizasyon algoritması

#yardımcı fonksiyonlar tanımla
seed=tf.random.normal([16, NOISE_DIM]) #sabit bir gürültü vektörü oluştur, eğitim sırasında aynı gürültü vektörünü kullanarak üretilen görüntülerin nasıl geliştiğini görmek için
def generate_and_save_images(model, epoch, test_input):
    predictions=model(test_input, training=False) #modeli kullanarak görüntüler üret
    fig=plt.figure(figsize=(4, 4)) #grafik oluştur
    for i in range(predictions.shape[0]):
        plt.subplot(4, 4, i+1) #subplot oluştur
        plt.imshow((predictions[i, :, :, 0] +1)/2,cmap="gray") #görüntüleri 0 ve 1 arasına rescale et
        plt.axis('off') #eksenleri kapat
    if not os.path.exists('generated_images'):
        os.makedirs('generated_images')
    plt.savefig(f'generated_images/image_at_epoch_{epoch:03d}.png') #görüntüyü kaydet
    plt.close() #grafiği kapat


# eğitim  fonksiyonu tanımla: generator ve discriminator modellerini eğitmek için

def train(data_set,epochs):
    for epoch in range(1,epochs+1):
        gen_loss_total=0 #generator toplam kaybi
        disc_loss_total=0
        batch_count=0

        for image_batch in data_set:
            noise=tf.random.normal([BATCH_SIZE, NOISE_DIM]) #gürültü vektörleri oluştur
            with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
                generated_images=generator(noise, training=True) #generatoru kullanarak sahte görüntüler üret
                real_output=discriminator(image_batch, training=True) #discriminatoru kullanarak gerçek görüntüleri değerlendir
                fake_output=discriminator(generated_images, training=True) #sahte görüntüleri değerlendir
                gen_loss=generator_loss(fake_output) #generator kaybını hesapla
                disc_loss=discriminator_loss(real_output, fake_output) #discriminator kaybını hesapla
            gradients_of_gen=gen_tape.gradient(gen_loss, generator.trainable_variables) #generator kaybına göre generatorun ağırlıklarının gradyanlarını hesapla
            gradients_of_disc=disc_tape.gradient(disc_loss, discriminator.trainable_variables)

            generator_optimizer.apply_gradients(zip(gradients_of_gen, generator.trainable_variables)) #generatorun ağırlıklarını güncelle
            discriminator_optimizer.apply_gradients(zip(gradients_of_disc, discriminator.trainable_variables))
            gen_loss_total += gen_loss
            disc_loss_total += disc_loss
            batch_count += 1
        print(f'Epoch {epoch}, Generator Loss: {gen_loss_total / batch_count:.3f}, Discriminator Loss: {disc_loss_total / batch_count:.3f}')
        generate_and_save_images(generator, epoch, seed) #her epoch sonunda görüntü üret ve kaydet

train(train_dataset, EPOCHS) #eğitim fonksiyonunu çağır, 50 epoch boyunca eğit
