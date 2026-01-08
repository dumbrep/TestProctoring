import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from keras_facenet import FaceNet
from typing import List
from rfdetr import RFDETRBase
from rfdetr.util.coco_classes import COCO_CLASSES

# --- Config ---
SIMILARITY_THRESHOLD = 0.68
RFDETR_CONFIDENCE_THRESHOLD = 0.5

# --- Initialize Models ---
app = FastAPI(title="Proctoring API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# FaceNet includes its own face detector (MTCNN)
embedder = FaceNet() 
rf_model = RFDETRBase()

# --- Utils ---
def cosine_similarity(a, b):
    # Add a small epsilon to avoid division by zero
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))

# --- API Endpoints ---
@app.post("/enroll-face")
async def enroll_face(files: List[UploadFile] = File(...)):
    """
    Enroll user's face from multiple images using FaceNet's detector.
    """
    embeddings = []
    required_size = (160, 160)

    for file in files:
        contents = await file.read()
        np_arr = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Use FaceNet's built-in extractor (MTCNN)
        faces = embedder.extract(frame_rgb, threshold=0.95)

        if len(faces) != 1:
            # This check is a safeguard; frontend should already filter this
            continue

        # Extract face pixels using the bounding box
        x1, y1, width, height = faces[0]['box']
        x2, y2 = x1 + width, y1 + height
        # Ensure coordinates are within image bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame_rgb.shape[1], x2), min(frame_rgb.shape[0], y2)
        
        face_pixels = frame_rgb[y1:y2, x1:x2]
        
        # Resize face to the model's required input size
        face_resized = cv2.resize(face_pixels, required_size)
        face_array = np.expand_dims(face_resized, axis=0)
        
        embedding = embedder.embeddings(face_array)[0]
        # Normalize the embedding vector
        embedding = embedding / (np.linalg.norm(embedding) + 1e-10)
        embeddings.append(embedding)

    if not embeddings:
        return {"success": False, "error": "No valid faces found in the provided images."}

    # Average the embeddings for a stable representation
    final_embedding = np.mean(embeddings, axis=0)
    final_embedding = final_embedding / (np.linalg.norm(final_embedding) + 1e-10)

    return {"success": True, "embedding": final_embedding.tolist()}

@app.post("/analyze-frame")
async def analyze_frame(
    file: UploadFile = File(...),
    reference_embedding: str = Form(...),
):
    """
    Analyze a frame for identity verification and phone detection.
    Face counting is now handled by the frontend.
    """
    ref_embedding = np.array([float(x) for x in reference_embedding.split(",")])
    
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    required_size = (160, 160)

    response = {
        "identity_verified": False,
        "similarity": None,
        "phone_detected": False,
    }

    # --- Identity Verification ---
    faces = embedder.extract(frame_rgb, threshold=0.95)

    if faces:
        # Assume the largest face is the correct one if multiple are found as a fallback
        main_face = max(faces, key=lambda x: x['box'][2] * x['box'][3])
        
        x1, y1, width, height = main_face['box']
        x2, y2 = x1 + width, y1 + height
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame_rgb.shape[1], x2), min(frame_rgb.shape[0], y2)

        face_pixels = frame_rgb[y1:y2, x1:x2]
        face_resized = cv2.resize(face_pixels, required_size)
        face_array = np.expand_dims(face_resized, axis=0)
        
        current_embedding = embedder.embeddings(face_array)[0]
        current_embedding = current_embedding / (np.linalg.norm(current_embedding) + 1e-10)

        sim = cosine_similarity(ref_embedding, current_embedding)
        response["similarity"] = sim
        response["identity_verified"] = sim >= SIMILARITY_THRESHOLD

    # --- Phone Detection (RF-DETR) ---
    pil_image = Image.fromarray(frame_rgb)
    pil_image = pil_image.resize((640, int(frame_rgb.shape[0] * 640 / frame_rgb.shape[1])))
    phone_detections = rf_model.predict(pil_image, threshold=RFDETR_CONFIDENCE_THRESHOLD)


    for class_id in phone_detections.class_id:
        class_name = COCO_CLASSES[class_id].lower()
        if "cell phone" in class_name:
            response["phone_detected"] = True
            break
            
    return response