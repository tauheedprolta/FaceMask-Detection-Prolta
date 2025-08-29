import streamlit as st
from PIL import Image
import numpy as np
import cv2
import os
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model

# Setting custom Page Title and Icon with layout and sidebar state
st.set_page_config(page_title='Face Mask Detector', page_icon='😷', layout='centered', initial_sidebar_state='expanded')

def local_css(file_name):
    """Apply custom CSS"""
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

def mask_image(image_path=None, frame=None, model=None, net=None):
    """
    Detect mask on either:
    1. Uploaded image -> image_path provided
    2. Webcam frame -> frame provided
    """
    if model is None:
        # Load face mask detector model
        model = load_model("mask_detector.model")

    if net is None:
        # Load face detector model
        prototxtPath = os.path.sep.join(["face_detector", "deploy.prototxt"])
        weightsPath = os.path.sep.join(["face_detector", "res10_300x300_ssd_iter_140000.caffemodel"])
        net = cv2.dnn.readNet(prototxtPath, weightsPath)

    if image_path is not None:
        image = cv2.imread(image_path)
    elif frame is not None:
        image = frame.copy()
    else:
        return None

    (h, w) = image.shape[:2]
    blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300),
                                 (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            (startX, startY) = (max(0, startX), max(0, startY))
            (endX, endY) = (min(w - 1, endX), min(h - 1, endY))

            face = image[startY:endY, startX:endX]
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224))
            face = img_to_array(face)
            face = preprocess_input(face)
            face = np.expand_dims(face, axis=0)

            (mask, withoutMask) = model.predict(face)[0]
            label = "Mask" if mask > withoutMask else "No Mask"
            color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
            label = "{}: {:.2f}%".format(label, max(mask, withoutMask) * 100)

            cv2.putText(image, label, (startX, startY - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
            cv2.rectangle(image, (startX, startY), (endX, endY), color, 2)

    # Return processed image in RGB for Streamlit
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def mask_detection():
    # Apply custom CSS
    local_css("css/styles.css")
    st.markdown('<h1 align="center">😷 Face Mask Detection</h1>', unsafe_allow_html=True)

    activities = ["Image", "Webcam"]
    st.sidebar.markdown("# Mask Detection on?")
    choice = st.sidebar.selectbox("Choose among the given options:", activities)

    # Load models once
    model = load_model("mask_detector.model")
    prototxtPath = os.path.sep.join(["face_detector", "deploy.prototxt"])
    weightsPath = os.path.sep.join(["face_detector", "res10_300x300_ssd_iter_140000.caffemodel"])
    net = cv2.dnn.readNet(prototxtPath, weightsPath)

    if choice == 'Image':
        st.markdown('<h2 align="center">Detection on Image</h2>', unsafe_allow_html=True)
        st.markdown("### Upload your image here ⬇")
        image_file = st.file_uploader("", type=['jpg', 'jpeg', 'png'])

        if image_file is not None:
            saved_path = './images/out.jpg'
            our_image = Image.open(image_file)
            our_image.save(saved_path)

            st.image(saved_path, caption='Uploaded Image', use_container_width=True)
            st.markdown('<h3 align="center">Image uploaded successfully!</h3>', unsafe_allow_html=True)

            if st.button('Process'):
                processed_image = mask_image(image_path=saved_path, model=model, net=net)
                st.image(processed_image, caption='Processed Image', use_container_width=True)

    elif choice == 'Webcam':
        st.markdown('<h2 align="center">Detection on Webcam</h2>', unsafe_allow_html=True)
        st.markdown('<h3 align="center">Starting webcam...</h3>', unsafe_allow_html=True)

        cap = cv2.VideoCapture(0)
        FRAME_WINDOW = st.image([])

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Process frame for mask detection
            processed_frame = mask_image(frame=frame, model=model, net=net)
            FRAME_WINDOW.image(processed_frame, use_container_width=True)

        cap.release()

# Run the Streamlit app
mask_detection()
