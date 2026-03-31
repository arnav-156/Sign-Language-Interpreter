# Sign Language Interpreter

A real-time sign language interpreter that runs off a live webcam feed. 

The goal was straightforward: build something that could work as a personal translator for deaf individuals without relying on a third-party human translator. 


## Tech Stack
* **Python** 
* **TensorFlow & Keras** for the CNN model
* **OpenCV** for manipulating the webcam feed and extracting hand features

## Setup

First, install the dependencies. 

> **Note:** This project was built in 2019. If you're running a modern version of Python, you might need to drop down to an older version (like 3.6 or 3.7) or update the code to work with TensorFlow 2.x, as the original dependencies are quite old.

```bash
python -m pip install -r install_packages.txt
```
*(If you have a GPU set up, use `install_packages_gpu.txt` instead.)*

## How it Works (and how to run it)

If you just want to run the pre-trained model:
1. Run `final.py`. This fires up your webcam and starts interpreting gestures. 

If you want to train from scratch or add custom gestures, here's the pipeline:

### 1. Calibrate your histogram
Start by running `set_hand_histogram.py`. This helps the computer figure out what is a hand and what is background. 

*Tip: Get this right. If the lighting is weird or the histogram is messy, the model will struggle. Once you have a clean histogram, save it in the `Code` folder. If you can't get it working, you can safely fallback to the `hist` file we included in the repo.*

### 2. Capture gestures
Run `create_gestures.py` to start capturing images of your hand making different signs. The script will save these images to build up your dataset. Alternatively, you can just use the pre-captured dataset we included.

### 3. Data Augmentation
Run `Rotate_images.py`. This flips the images you captured to artificially increase the size of your training set. It prevents overfitting and helps the model generalize better.

### 4. Splitting & Training
* Run `load_images.py` to split your data into training, validation, and test sets.
* Run `cnn_model_train.py` to actually train the Keras model.
* Once trained, run `final.py` to test it live.

## Code Example

Here's the core of the CNN architecture we used. It's a standard sequential model with alternating convolutional and max-pooling layers, followed by a dense network. Nothing overly fancy, but it gets the job done reliably.

```python
def cnn_model():
    num_of_classes = get_num_of_classes()
    model = Sequential()
    
    model.add(Conv2D(16, (2,2), input_shape=(image_x, image_y, 1), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding='same'))
    
    model.add(Conv2D(32, (3,3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(3, 3), strides=(3, 3), padding='same'))
    
    model.add(Conv2D(64, (5,5), activation='relu'))
    model.add(MaxPooling2D(pool_size=(5, 5), strides=(5, 5), padding='same'))
    
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(num_of_classes, activation='softmax'))
    
    sgd = optimizers.SGD(lr=1e-2)
    model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])
    
    # Save the best model
    filepath="cnn_model_keras2.h5"
    checkpoint1 = ModelCheckpoint(filepath, monitor='val_acc', verbose=1, save_best_only=True, mode='max')
    
    return model, [checkpoint1]
```

## Features & Performance

The model hits >95% prediction accuracy on 44 distinct ASL characters. 

If anyone wants to pick this up where we left off, some obvious next steps would be:
* **API/Cloud Deployment:** Wrap this in a lightweight Flask/FastAPI backend instead of running it locally.
* **More signs:** 44 characters is basically just the alphabet and some digits. Expanding the vocabulary would make it practically useful in the real world.
* **Continuous learning:** A way for users to flag incorrect predictions to improve the model over time.



