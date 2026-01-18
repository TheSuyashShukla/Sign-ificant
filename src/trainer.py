import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint

class ModelTrainer:
    def __init__(self, data_dir="dataset", model_save_path="Models/custom_model.h5"):
        self.data_dir = data_dir
        self.model_save_path = model_save_path
        self.img_size = 300
        self.batch_size = 32
        
    def get_classes(self):
        if not os.path.exists(self.data_dir):
            return []
        return sorted([d for d in os.listdir(self.data_dir) if os.path.isdir(os.path.join(self.data_dir, d))])

    def train(self, epochs=10):
        classes = self.get_classes()
        if not classes:
            print("No classes found!")
            return False, "No classes found in dataset"
            
        num_classes = len(classes)
        print(f"Found classes: {classes}")
        
        # Save labels
        with open("Models/labels.txt", "w") as f:
            for i, c in enumerate(classes):
                f.write(f"{i} {c}\n")

        datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2,
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1
        )

        train_generator = datagen.flow_from_directory(
            self.data_dir,
            target_size=(self.img_size, self.img_size),
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training'
        )

        validation_generator = datagen.flow_from_directory(
            self.data_dir,
            target_size=(self.img_size, self.img_size),
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation'
        )
        
        if train_generator.samples == 0:
             return False, "No images found in dataset"

        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=(self.img_size, self.img_size, 3)),
            MaxPooling2D(2, 2),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),
            Conv2D(128, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),
            Flatten(),
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(num_classes, activation='softmax')
        ])

        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        
        if not os.path.exists("Models"):
            os.makedirs("Models")
            
        history = model.fit(
            train_generator,
            epochs=epochs,
            validation_data=validation_generator
        )
        
        model.save(self.model_save_path)
        return True, "Training Completed"
