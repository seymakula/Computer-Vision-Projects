#import libriaries
import cv2
import numpy as np  
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

#load the dataset
(x_train,y_train), (x_test,y_test) = mnist.load_data() 
print("x_train shape:", x_train.shape)
print("y_train shape:", y_train.shape)
#image preprocessing
img=x_train[5] #selecting the first image from the training set
stages={"original": img} #creating a dictionary to store the different stages of image processing

#histogram equalization
eq=cv2.equalizeHist(img) #applying histogram equalization to enhance the contrast of the image
stages["histogram equalization"]=eq #storing the histogram equalized image in the stages dictionary

#gaussing blur : gaussian blur is used to reduce noise and detail in the image
blur=cv2.GaussianBlur(eq,(5,5),0) #applying Gaussian blur to the histogram equalized image, 5 5 is the kernel size and 0 is the standard deviation
stages["gaussian blur"]=blur #storing the blurred image in the stages dictionary


#canny edge detection : canny edge detection is used to detect edges in the image

edges=cv2.Canny(blur,50,150) #applying Canny edge detection to the blurred image, 50 and 150 are the lower and upper thresholds for edge detection
stages["canny edge detection"]=edges #storing the edge detected image in the stages dictionary
#görselleştirme
fig, axs = plt.subplots(2, 2, figsize=(6, 6)) #creating a figure with 1 row and 4 columns to display the images
axes=axs.flat
for ax, (stage, image) in zip(axes, stages.items()): #iterating through the stages dictionary and the axes
    ax.imshow(image, cmap='gray') #displaying the image in grayscale
    ax.set_title(stage) #setting the title of the subplot to the stage name
    ax.axis('off') #turn ing off the axis
plt.suptitle("Image Processing Stages") #setting the overall title of the figure
plt.tight_layout() #adjusting the layout of the subplots
plt.show() #displaying the figure

#preprocessing function to normalize and reshape the data
def preprocess_image(img):
    img_eq=cv2.equalizeHist(img) 
    img_blur=cv2.GaussianBlur(img_eq,(5,5),0) #gaussian blur 
    img_edges=cv2.Canny(img_blur,50,150) #canny edge detection 
    features=img_edges.flatten()/255.0 #flattening and normalizing the image
    return features
num_train=10000
num_test=2000
x_train_processed=np.array([preprocess_image(img) for img in x_train[:num_train]]) #preprocessing the training images
y_train_sub=y_train[:num_train] #selecting the corresponding labels for the training images x
x_test_processed=np.array([preprocess_image(img) for img in x_test[:num_test]]) #preprocessing the test images
y_test_sub=y_test[:num_test] #selecting the corresponding labels for the test images

#building the ANN model
model=Sequential([
    Dense(128, activation='relu', input_shape=(784,)), #input layer with 128 neurons and relu activation function 28*28=784
    Dropout(0.5), #dropout layer with 50% dropout rate overfitting prevention
    Dense(64, activation='relu'), #hidden layer with 64 neurons and relu activation function
    Dense(10, activation='softmax') #output layer with 10 neurons (one for each class) and softmax activation function
]
    
) #creating a sequential model
#compiling the model
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
) #compiling the model with Adam optimizer and sparse categorical crossentropy loss function

#modal summary
print(model.summary())  #printing the summary of the model architecture

#training the model
history=model.fit(x_train_processed, y_train_sub,
                    validation_data=(x_test_processed,y_test_sub),
                    epochs=50,
                    batch_size=32,
                    verbose=2
                ) #training the model for 10 epochs with a batch size of 32 and using 20% of the training data for validation 
#evaulate the model performance
test_loss, test_accuracy=model.evaluate(x_test_processed, y_test_sub) #evaluating the model on the test data 
print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}") #printing the test loss and accuracy

#plot training history
plt.figure(figsize=(12, 5)) #creating a figure with size 12x5
plt.subplot(1, 2, 1) #creating a subplot for loss
plt.plot(history.history['loss'], label='Training Loss') #plotting the training loss 
plt.plot(history.history['val_loss'], label='Validation Loss') #plotting the validation loss
plt.title('Loss') #setting the title of the subplot
plt.xlabel('Epochs') #setting the x-axis label
plt.ylabel('Loss') #setting the y-axis label
plt.legend() #adding a legend to the subplot
plt.subplot(1, 2, 2) #creating a subplot for accuracy
plt.plot(history.history['accuracy'], label='Training Accuracy') #plotting the training accuracy
plt.plot(history.history['val_accuracy'], label='Validation Accuracy') #plotting the validation accuracy
plt.title('Accuracy') #setting the title of the subplot
plt.xlabel('Epochs') #setting the x-axis label
plt.ylabel('Accuracy') #setting the y-axis label
plt.legend() #adding a legend to the subplot
plt.tight_layout() #adjusting the layout of the subplots
plt.show() #displaying the figure

