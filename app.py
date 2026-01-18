import streamlit as st
import cv2
import av
import os
import threading
import numpy as np
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

from src.collector import DataCollector
from src.trainer import ModelTrainer
from src.predictor import SignPredictor

st.set_page_config(page_title="Sign-ificant", page_icon="✋", layout="wide")

st.title("✋ Sign-ificant: Sign Language Detection")

# Sidebar
st.sidebar.title("Navigation")
app_mode = st.sidebar.selectbox("Choose Mode", ["Data Collection", "Training", "Live Translation"])

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

# --- PROCESSORS ---

class CollectionProcessor(VideoProcessorBase):
    def __init__(self):
        self.collector = DataCollector()
        self.class_name = ""
        self.recording = False
        
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        
        # Process and save if recording
        # calls process_frame(img, save=bool, class_name=str)
        # Note: We need to ensure thread safety if writing files, 
        # but for simple usage this is okay.
        
        processed_img, _ = self.collector.process_frame(img, save=self.recording, class_name=self.class_name)
        
        if processed_img is None:
             return av.VideoFrame.from_ndarray(img, format="bgr24")

        return av.VideoFrame.from_ndarray(processed_img, format="bgr24")

class PredictionProcessor(VideoProcessorBase):
    def __init__(self):
        self.predictor = SignPredictor()
        
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        
        imgOutput, prediction = self.predictor.predict(img)
        
        return av.VideoFrame.from_ndarray(imgOutput, format="bgr24")

# --- MODES ---

if app_mode == "Data Collection":
    st.header("Data Collection Setup")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        class_name = st.text_input("Enter Class Name (e.g., A, Hello):")
        recording = st.checkbox("Record / Save Frames", value=False)
        st.info("WebRTC Mode: Click 'START' below to enable camera.")

    with col2:
        ctx = webrtc_streamer(
            key="collection", 
            video_processor_factory=CollectionProcessor,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={"video": True, "audio": False}
        )
        
        if ctx.video_processor:
            ctx.video_processor.class_name = class_name
            ctx.video_processor.recording = recording
        
        if recording and not class_name:
            st.warning("Please enter a class name to save!")

elif app_mode == "Training":
    st.header("Model Training Studio")
    
    trainer = ModelTrainer()
    classes = trainer.get_classes()
    
    st.info(f"Detected Classes ({len(classes)}): {', '.join(classes)}")
    
    epochs = st.number_input("Epochs", min_value=1, value=10)
    
    if st.button("Start Training"):
        with st.spinner("Training Model... This may take a while."):
            success, message = trainer.train(epochs=epochs)
            if success:
                st.success(message)
                st.balloons()
            else:
                st.error(message)

elif app_mode == "Live Translation":
    st.header("Real-time Translation")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        ctx = webrtc_streamer(
            key="prediction", 
            video_processor_factory=PredictionProcessor,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={"video": True, "audio": False}
        )
        
    with col2:
        st.subheader("Results")
        # Since the prediction happens in the WebRTC thread (on server),
        # getting the text OUT to Streamlit UI (main thread) is tricky 
        # without a queue or shared state. 
        # For this version, the text is drawn ON THE IMAGE by the predictor.
        
        st.info("The predicted text corresponds to the labels trained.")
        st.markdown("**Note:** TTS is disabled in cloud mode.")

st.sidebar.markdown("---")
st.sidebar.info("Deployed with Streamlit & WebRTC")
