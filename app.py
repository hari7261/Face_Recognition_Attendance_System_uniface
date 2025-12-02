from uniface import RetinaFace, ArcFace, compute_similarity
import gradio as gr
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import os
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Initialize face detection and recognition models
detector = RetinaFace()
recognizer = ArcFace()

# Create necessary directories
DATA_DIR = Path("face_data")
ATTENDANCE_DIR = Path("attendance_records")
DATA_DIR.mkdir(exist_ok=True)
ATTENDANCE_DIR.mkdir(exist_ok=True)

# Database files
FACE_DB_FILE = DATA_DIR / "face_database.pkl"
USER_DB_FILE = DATA_DIR / "user_database.pkl"
ATTENDANCE_FILE = ATTENDANCE_DIR / f"attendance_{datetime.now().strftime('%Y_%m_%d')}.csv"

# Initialize databases
if FACE_DB_FILE.exists():
    with open(FACE_DB_FILE, 'rb') as f:
        face_database = pickle.load(f)
else:
    face_database = {}

if USER_DB_FILE.exists():
    with open(USER_DB_FILE, 'rb') as f:
        user_database = pickle.load(f)
else:
    user_database = {}

# Initialize attendance file
if not ATTENDANCE_FILE.exists():
    df_attendance = pd.DataFrame(columns=['Timestamp', 'User_ID', 'Name', 'Roll_No', 'Status'])
    df_attendance.to_csv(ATTENDANCE_FILE, index=False)

class FaceAttendanceSystem:
    def __init__(self):
        self.camera = None
        self.recognition_threshold = 0.4
        self.current_frame = None
        
    def start_camera(self):
        if self.camera is None or not self.camera.isOpened():
            self.camera = cv2.VideoCapture(0)
            if not self.camera.isOpened():
                return False, "Cannot open camera"
        return True, "Camera started successfully"
    
    def stop_camera(self):
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        return "Camera stopped"
    
    def capture_frame(self):
        if self.camera is None or not self.camera.isOpened():
            return None
        ret, frame = self.camera.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.current_frame = frame_rgb
            return frame_rgb
        return None
    
    def register_face(self, name, roll_no, image):
        if image is None:
            return "No image provided", None
        
        if isinstance(image, np.ndarray):
            frame = image
        else:
            frame = np.array(image)
        
        try:
            faces = detector.detect(frame)
            
            if len(faces) == 0:
                return "No face detected", None
            elif len(faces) > 1:
                return "Multiple faces detected", None
            
            face = faces[0]
            landmarks = face['landmarks']
            embedding = recognizer.get_normalized_embedding(frame, landmarks)
            
            if embedding is None or len(embedding) == 0:
                return "Could not extract face features", None
            
            user_id = f"USER_{len(user_database) + 1:03d}"
            
            face_database[user_id] = embedding
            user_database[user_id] = {
                'name': name,
                'roll_no': roll_no,
                'registration_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            with open(FACE_DB_FILE, 'wb') as f:
                pickle.dump(face_database, f)
            with open(USER_DB_FILE, 'wb') as f:
                pickle.dump(user_database, f)
            
            return f"Successfully registered {name} (Roll No: {roll_no}) as {user_id}", user_id
            
        except Exception as e:
            return f"Error: {str(e)}", None
    
    def recognize_face(self, frame):
        if not face_database:
            return frame, "No registered users", []
        
        try:
            faces = detector.detect(frame)
            
            if len(faces) == 0:
                return frame, "No face detected", []
            
            frame_with_boxes = frame.copy()
            recognized_users = []
            
            for face in faces:
                bbox = face['bbox']
                landmarks = face['landmarks']
                x1, y1, x2, y2 = bbox
                
                cv2.rectangle(frame_with_boxes, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                
                embedding = recognizer.get_normalized_embedding(frame, landmarks)
                
                if embedding is not None:
                    best_match = None
                    best_score = 0
                    
                    for user_id, db_embedding in face_database.items():
                        similarity = compute_similarity(embedding, db_embedding)
                        
                        if similarity > best_score and similarity > self.recognition_threshold:
                            best_score = similarity
                            best_match = user_id
                    
                    if best_match:
                        user_info = user_database[best_match]
                        recognized_users.append({
                            'user_id': best_match,
                            'name': user_info['name'],
                            'roll_no': user_info['roll_no'],
                            'confidence': best_score
                        })
                        
                        self.mark_attendance(best_match)
                        
                        cv2.putText(frame_with_boxes, 
                                   f"{user_info['name']}", 
                                   (int(x1), int(y1)-10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 
                                   0.5, (0, 255, 0), 2)
                        cv2.putText(frame_with_boxes, 
                                   f"{best_score:.2f}", 
                                   (int(x1), int(y2)+20), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 
                                   0.4, (0, 255, 0), 1)
            
            if recognized_users:
                status = f"Recognized {len(recognized_users)} user(s)"
            else:
                status = "Unknown user"
            
            return frame_with_boxes, status, recognized_users
            
        except Exception as e:
            return frame, f"Error: {str(e)}", []
    
    def mark_attendance(self, user_id):
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        user_info = user_database.get(user_id)
        
        if not user_info:
            return
        
        df = pd.read_csv(ATTENDANCE_FILE)
        today = datetime.now().strftime("%Y-%m-%d")
        
        already_marked = df[
            (df['User_ID'] == user_id) & 
            (df['Timestamp'].str.startswith(today))
        ].shape[0] > 0
        
        if not already_marked:
            new_entry = {
                'Timestamp': current_time,
                'User_ID': user_id,
                'Name': user_info['name'],
                'Roll_No': user_info['roll_no'],
                'Status': 'Present'
            }
            
            df = pd.concat([df, pd.DataFrame([new_entry])], ignore_index=True)
            df.to_csv(ATTENDANCE_FILE, index=False)
            
            user_database[user_id]['last_attendance'] = current_time
            with open(USER_DB_FILE, 'wb') as f:
                pickle.dump(user_database, f)
    
    def get_attendance_report(self):
        if ATTENDANCE_FILE.exists():
            df = pd.read_csv(ATTENDANCE_FILE)
            return df
        return pd.DataFrame()
    
    def get_registered_users(self):
        users_list = []
        for user_id, info in user_database.items():
            users_list.append({
                'User ID': user_id,
                'Name': info['name'],
                'Roll No': info['roll_no'],
                'Registered On': info.get('registration_date', 'N/A'),
                'Last Attendance': info.get('last_attendance', 'Never')
            })
        return pd.DataFrame(users_list)

system = FaceAttendanceSystem()

def start_camera_interface():
    success, message = system.start_camera()
    return message

def capture_and_register(name, roll_no):
    if not name or not roll_no:
        return "Please provide both name and roll number", None
    
    frame = system.capture_frame()
    if frame is None:
        return "Camera not started", None
    
    message, user_id = system.register_face(name, roll_no, frame)
    
    try:
        faces = detector.detect(frame)
        if faces:
            bbox = faces[0]['bbox']
            x1, y1, x2, y2 = bbox
            frame_with_box = frame.copy()
            cv2.rectangle(frame_with_box, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            return message, frame_with_box
    except:
        pass
    
    return message, frame

def detect_and_recognize():
    frame = system.capture_frame()
    if frame is None:
        return None, "Camera not available", ""
    
    frame_with_boxes, status, recognized_users = system.recognize_face(frame)
    
    user_list = []
    for user in recognized_users:
        user_list.append(f"{user['name']} ({user['roll_no']}) - {user['confidence']:.2f}")
    
    return frame_with_boxes, status, "\n".join(user_list) if user_list else "No users recognized"

def get_todays_attendance():
    df = system.get_attendance_report()
    if df.empty:
        return "No attendance records"
    return df.to_string(index=False)

def get_all_users():
    df = system.get_registered_users()
    if df.empty:
        return "No users registered"
    return df.to_string(index=False)

with gr.Blocks(title="Face Attendance System", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎯 Face Recognition Attendance System")
    gr.Markdown("### Using UniFace (RetinaFace + ArcFace)")
    
    with gr.Tab("📷 Camera"):
        gr.Markdown("### Camera Management")
        with gr.Row():
            start_btn = gr.Button("▶️ Start Camera", variant="primary")
            stop_btn = gr.Button("⏹️ Stop Camera", variant="secondary")
        camera_status = gr.Textbox(label="Status", interactive=False)
        preview = gr.Image(label="Preview", interactive=False)
    
    with gr.Tab("� Register"):
        gr.Markdown("### Register New User")
        with gr.Row():
            with gr.Column():
                name_input = gr.Textbox(label="Full Name", placeholder="Enter name")
                roll_no_input = gr.Textbox(label="Roll Number", placeholder="Enter roll no")
                register_btn = gr.Button("📸 Capture & Register", variant="primary")
            with gr.Column():
                registration_output = gr.Textbox(label="Status", interactive=False)
                registration_image = gr.Image(label="Captured Face", interactive=False)
    
    with gr.Tab("✅ Attendance"):
        gr.Markdown("### Mark Attendance")
        detect_btn = gr.Button("🔍 Detect & Recognize", variant="primary")
        detection_image = gr.Image(label="Detection Result", interactive=False)
        with gr.Row():
            detection_status = gr.Textbox(label="Status", interactive=False)
            recognized_users = gr.Textbox(label="Recognized Users", lines=3, interactive=False)
    
    with gr.Tab("📊 Reports"):
        gr.Markdown("### Reports")
        with gr.Row():
            attendance_btn = gr.Button("📋 Today's Attendance", variant="primary")
            users_btn = gr.Button("👥 All Users", variant="secondary")
        report_output = gr.Textbox(label="Report", lines=10, interactive=False)
    
    start_btn.click(start_camera_interface, inputs=None, outputs=camera_status)
    stop_btn.click(system.stop_camera, inputs=None, outputs=camera_status)
    register_btn.click(capture_and_register, inputs=[name_input, roll_no_input], outputs=[registration_output, registration_image])
    detect_btn.click(detect_and_recognize, inputs=None, outputs=[detection_image, detection_status, recognized_users])
    attendance_btn.click(get_todays_attendance, inputs=None, outputs=report_output)
    users_btn.click(get_all_users, inputs=None, outputs=report_output)

if __name__ == "__main__":
    print("Starting Face Attendance System...")
    print("Models: RetinaFace (detection) + ArcFace (recognition)")
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)