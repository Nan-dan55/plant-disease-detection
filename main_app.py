# Library imports
import numpy as np
import streamlit as st
import cv2
from keras.models import load_model
import tensorflow as tf

# Workaround: avoid Mac Metal/MPSGraph crash by using CPU only
try:
    tf.config.set_visible_devices([], 'GPU')
except Exception:
    pass

# Loading the Model
model = load_model('plant_disease_model.h5')
                    
# Name of Classes (ensure this matches training class_indices order)
CLASS_NAMES = ('Corn-Common_rust', 'Potato-Early_blight', 'Tomato-Bacterial_spot')

# Setting Title of App
st.title("Plant Disease Detection")
st.markdown("Upload an image of the plant leaf")

# Uploading the dog image
plant_image = st.file_uploader("Choose an image...", type = "jpg")
submit = st.button('predict Disease')

# On predict button click
if submit:
    if plant_image is not None:
        # Convert the file to an opencv image.
        file_bytes = np.asarray (bytearray(plant_image.read()), dtype = np.uint8)
        opencv_image = cv2.imdecode(file_bytes, 1)
        
        # Convert to RGB for both display and model input
        opencv_image = cv2.cvtColor(opencv_image, cv2.COLOR_BGR2RGB)
        st.image(opencv_image, channels="RGB")
        
        # Resize to model input size for MobileNetV2 retrained model
        opencv_image = cv2.resize(opencv_image, (224, 224))

        # Normalize to [0,1] using 255.0 and float32
        opencv_image = opencv_image.astype("float32") / 255.0

        # Add batch dimension
        batch = np.expand_dims(opencv_image, axis=0)
        
        #Make Prediction
        Y_pred = model.predict(batch)
        y = Y_pred[0]
        top_idx = int(np.argmax(y))
        result = CLASS_NAMES[top_idx]

        # Show prediction with confidence and uncertainty handling
        confidence = float(np.max(y))
        threshold = 0.60
        # Additional demo-safe rule: if low-ish confidence and top-2 are close, show both
        top2 = np.argsort(-y)[:2]
        gap = float(y[top2[0]] - y[top2[1]])
        if confidence < 0.80 and gap <= 0.10:
            a, b = CLASS_NAMES[int(top2[0])], CLASS_NAMES[int(top2[1])]
            st.warning(str(
                f"Uncertain between {a} ({float(y[top2[0]]):.2%}) and {b} ({float(y[top2[1]]):.2%})."
            ))
        elif confidence < threshold:
            st.warning(str(
                f"Low confidence ({confidence:.2%}). The model is uncertain. Top guess: {result}."
            ))
        else:
            st.title(str("Prediction: "+ result + f"  (confidence: {confidence:.2%})"))

        # Show full probabilities
        probs_list = [f"{CLASS_NAMES[i]}: {float(y[i]):.2%}" for i in range(len(CLASS_NAMES))]
        st.write("Class probabilities:")
        for p in probs_list:
            st.write("- ", p)
