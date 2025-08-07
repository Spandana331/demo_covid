import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from tensorflow.keras.preprocessing import image

classs=["Covid19","Normal","Pneumonia"]

ml=load_model("C:\\Users\\Bayyapu spandana\\OneDrive\\문서\\DEMO-COVID\\Data\\covid_pneu_model.h5")
img=image.load_img("C:\\Users\\Bayyapu spandana\\OneDrive\\문서\\DEMO-COVID\\Data\\test\\COVID19\\COVID19(463).jpg",target_size=(224, 224))
img=image.img_to_array(img)
img = np.expand_dims(img, axis=0)        
img = img / 255.0

prd=ml.predict(img)
ind=np.argmax(prd[0])
print(prd)


