import os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue

# Import from our custom modules
from config import DB_PATH, IMAGE_STORAGE_PATH, COLLECTION_NAME, VECTOR_SIZE
from ai_model import extract_vector_from_image

# Initialize FastAPI Application
app = FastAPI(title="Local Signature Verification Service", version="1.1")

# Initialize Qdrant Client
qdrant_client = QdrantClient(path=DB_PATH)

# Initialize Qdrant Collection on startup
try:
    qdrant_client.get_collection(collection_name=COLLECTION_NAME)
except Exception:
    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )

# [POST] Endpoint to register a new signature
@app.post("/api/v1/save")
async def save_signature(
    id: int = Form(...),
    name: str = Form(...),
    file: UploadFile = File(...)
):
    try:
        safe_name = name.replace(" ", "_").lower()
        file_extension = os.path.splitext(file.filename)[1]
        local_file_name = f"{id}_{safe_name}{file_extension}"
        local_file_path = os.path.join(IMAGE_STORAGE_PATH, local_file_name)
        
        with open(local_file_path, "wb") as f:
            f.write(await file.read())
        
        # Extract features using our modular function
        vector = extract_vector_from_image(local_file_path)
        
        # Save to Vector DB
        qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            wait=True,
            points=[
                PointStruct(
                    id=id,
                    vector=vector,
                    payload={
                        "name": name,
                        "image_path": os.path.abspath(local_file_path)
                    }
                )
            ]
        )
        
        return {
            "success": True, 
            "message": f"Signature for '{name}' has been successfully saved.",
            "saved_path": local_file_path
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Registration failed: {str(e)}")

# [POST] Endpoint to verify an incoming signature
@app.post("/api/v1/verify")
async def verify_signature(
    name: str = Form(...),
    threshold: float = Form(0.80),
    file: UploadFile = File(...)
):
    try:
        temp_path = f"temp_{file.filename}"
        with open(temp_path, "wb") as f:
            f.write(await file.read())
            
        # Extract features using our modular function
        query_vector = extract_vector_from_image(temp_path)
        
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        # Filtered Vector Search
        # Filtered Vector Search using the updated query_points API
        search_result = qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=Filter(
                must=[FieldCondition(key="name", match=MatchValue(value=name))]
            ),
            limit=1  # Get only the closest match
        ).points  # .points ekleyerek gelen sonuç listesine erişiyoruz
        
        # If no records exist for that name
        if not search_result:
            return {
                "is_registered": False,
                "message": f"No registered signature found for '{name}'.",
                "similarity_score": 0.0
            }
            
        best_match = search_result[0]
        similarity_score = float(best_match.score)
        stored_image_path = best_match.payload["image_path"]
        
        is_verified = similarity_score >= threshold
        
        return {
            "is_registered": is_verified,
            "similarity_score": round(similarity_score, 4),
            "threshold": threshold,
            "message": "Signature verified successfully." if is_verified else "Signature mismatch (low similarity score).",
            "database_original_image": stored_image_path
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Verification failed: {str(e)}")