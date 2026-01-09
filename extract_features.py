import os
import pickle
import numpy as np
from PIL import Image
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.models import Model

# Load VGG16 model
vgg = VGG16()
vgg = Model(inputs=vgg.inputs, outputs=vgg.layers[-2].output)

image_folder = "dataset/Images"
features = {}

for img_name in os.listdir(image_folder):
    img_path = os.path.join(image_folder, img_name)
    img = Image.open(img_path).resize((224, 224))
    img = np.array(img)

    if img.shape[2] == 4:
        img = img[:, :, :3]

    img = img.reshape((1, img.shape[0], img.shape[1], img.shape[2]))
    img = preprocess_input(img)

    feature = vgg.predict(img, verbose=0)
    features[img_name] = feature

# Save features
pickle.dump(features, open("models/features.pkl", "wb"))
print("✅ Image features extracted and saved")
