from google.colab import drive
import os
import shutil
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
drive.mount('/content/drive')
zip_path = "/content/drive/MyDrive/faces_dataset.zip"
extract_dir = "/content/faces_data"

if os.path.exists(extract_dir):
    shutil.rmtree(extract_dir)

print("📦 Đang giải nén dữ liệu...")
!unzip -q "{zip_path}" -d "{extract_dir}"


data_dir = extract_dir
subdirs = os.listdir(extract_dir)
if len(subdirs) == 1 and os.path.isdir(os.path.join(extract_dir, subdirs[0])):
    data_dir = os.path.join(extract_dir, subdirs[0])

img_width, img_height = 200, 200
batch_size = 32

datagen = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest",
    validation_split=0.2 
)

print("\n🔄 Đang nạp dữ liệu Huấn luyện (80%)...")
train_generator = datagen.flow_from_directory(
    data_dir,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    class_mode="categorical",
    subset='training'
)

print("\n🔄 Đang nạp dữ liệu Kiểm tra (20%)...")
val_generator = datagen.flow_from_directory(
    data_dir,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    class_mode="categorical",
    subset='validation'
)

class_names = list(train_generator.class_indices.keys())
with open("face_names.txt", "w", encoding="utf-8") as f:
    for name in class_names:
        f.write(name + "\n")

model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(img_width, img_height, 3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation="relu"),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(256, activation="relu"),
    Dropout(0.5),
    Dense(train_generator.num_classes, activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

print("\n🚀 BẮT ĐẦU HUẤN LUYỆN (15 Epochs)...")
history = model.fit(train_generator, validation_data=val_generator, epochs=15)

model.save("face_model.h5")
shutil.copy("face_model.h5", "/content/drive/MyDrive/face_model.h5")
shutil.copy("face_names.txt", "/content/drive/MyDrive/face_names.txt")

print("\n🎉 HOÀN TẤT! Đã lưu face_model.h5 và face_names.txt về Google Drive.")
