import streamlit as st
from ultralytics import YOLO
import cv2
from PIL import Image
import tempfile
import pandas as pd

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Crowd Analytics System", page_icon="👥", layout="wide")

# --- LOAD AI MODEL (Upgraded to Medium) ---
@st.cache_resource
def load_model():
    # Swapped 'n' for 'm' to use the more accurate Medium model
    return YOLO('yolov8m.pt') 

model = load_model()

st.title("👥 Advanced Crowd Analytics & Tracking")
st.markdown("Upload historical photos or videos to analyze crowd density and track unique individuals over time.")

# --- SIDEBAR ---
st.sidebar.header("Upload Data")
data_type = st.sidebar.radio("Select Data Type:", ("Image", "Video"))
uploaded_file = st.sidebar.file_uploader(f"Upload a crowd {data_type.lower()}", type=['jpg', 'jpeg', 'png', 'mp4'])
confidence = st.sidebar.slider("AI Confidence Threshold", 0.1, 1.0, 0.35)

# --- MAIN LOGIC ---
if uploaded_file is not None:
    
    # [IMAGE PROCESSING REMAINS MOSTLY THE SAME]
    if data_type == "Image":
        image = Image.open(uploaded_file)
        with st.spinner('Analyzing image with YOLOv8m...'):
            results = model.predict(image, conf=confidence, classes=[0])
            result = results[0]
            person_count = len(result.boxes)
            
            annotated_img = result.plot()
            annotated_img = annotated_img[:, :, ::-1]

        st.success(f"Analysis Complete! Found **{person_count}** people.")
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Original", use_column_width=True)
        with col2:
            st.image(annotated_img, caption="AI Analysis", use_column_width=True)

    # [VIDEO PROCESSING - NOW WITH TRACKING]
    elif data_type == "Video":
        st.info("Video processing extracts frames and tracks unique individuals using ByteTrack.")
        
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_file.read())
        cap = cv2.VideoCapture(tfile.name)
        
        frame_counts = []
        unique_people = set() # This will store the unique IDs of people tracked
        frame_number = 0
        
        progress_bar = st.progress(0)
        video_placeholder = st.empty()
        
        max_frames_to_process = 150 # Process more frames to allow tracking to work
        
        while cap.isOpened() and frame_number < max_frames_to_process:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Run AI TRACKING on the frame (persist=True enables tracking)
            results = model.track(frame, persist=True, conf=confidence, classes=[0], verbose=False)
            
            # Check if any people were detected and tracked
            if results[0].boxes.id is not None:
                # Get the tracking IDs for this frame
                track_ids = results[0].boxes.id.int().cpu().tolist()
                
                # Add IDs to our set. Sets automatically ignore duplicates!
                for track_id in track_ids:
                    unique_people.add(track_id)
                    
                current_count = len(track_ids)
            else:
                current_count = 0
                
            frame_counts.append({"Frame": frame_number, "People in Frame": current_count})
            
            # Update UI every 3 frames to keep it smooth but fast
            if frame_number % 3 == 0:
                annotated_frame = results[0].plot()
                annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(annotated_frame, channels="RGB", use_column_width=True)
                
            frame_number += 1
            progress_bar.progress(min(frame_number / max_frames_to_process, 1.0))

        cap.release()
        
        # --- NEW TRACKING DASHBOARD ---
        st.success("Video Tracking Complete!")
        
        # Display Key Metrics
        m1, m2 = st.columns(2)
        m1.metric(label="Total UNIQUE People Tracked", value=f"{len(unique_people)} people", help="The total number of distinct individuals who passed through the video.")
        
        if frame_counts:
            df = pd.DataFrame(frame_counts)
            m2.metric("Peak Crowd Density (At One Time)", f"{int(df['People in Frame'].max())} people")
            
            st.subheader("Crowd Flow (People present per frame)")
            st.area_chart(df.set_index("Frame"))

else:
    st.info("Please upload an image or video to begin analysis.")