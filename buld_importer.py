import os
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, Distance, VectorParams

# Kendi yazdığımız modüllerden ayarları ve yapay zeka fonksiyonunu çekiyoruz
from config import DB_PATH, COLLECTION_NAME, VECTOR_SIZE
from ai_model import extract_vector_from_image

# --- CONFIGURATION ---
# Temizlenmiş imza klasörlerinizin (001, 002 vb.) bulunduğu ana dizin
DATASET_PATH = "./data" 

# Kabul edilecek imza görsel formatları
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

# Her kişiden (klasörden) alınacak maksimum imza sayısı
MAX_SIGNATURES_PER_PERSON = 5

# Qdrant'a her seferinde kaçar adet vektör gönderileceği (Bellek ve hız optimizasyonu için)
BATCH_SIZE = 100

def run_bulk_ingestion(dataset_path: str):
    """
    Scans the dataset directory, extracts features for up to 5 signatures per folder,
    and uploads points to the Qdrant vector database in optimized batches.
    """
    if not os.path.exists(dataset_path):
        print(f"[ERROR] Dataset path not found: {dataset_path}")
        return

    # Qdrant istemcisini lokal disk modunda başlatıyoruz
    # (DİKKAT: Bu esnada uvicorn sunucunuz kapalı olmalıdır)
    qdrant_client = QdrantClient(path=DB_PATH)

    # Koleksiyon yoksa sıfırdan oluşturuyoruz
    try:
        qdrant_client.get_collection(collection_name=COLLECTION_NAME)
        print(f"[INFO] Using existing Qdrant collection: '{COLLECTION_NAME}'")
    except Exception:
        print(f"[INFO] Creating new Qdrant collection: '{COLLECTION_NAME}'")
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )

    print(f"[INFO] Starting bulk ingestion from: {os.path.abspath(dataset_path)}")
    
    # Sadece klasör olan alt dizinleri listele ve sırala (001, 002, 003...)
    folder_names = sorted([f for f in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, f))])
    
    points_batch = []
    total_saved_signatures = 0
    total_processed_people = 0

    for folder_name in folder_names:
        person_directory = os.path.join(dataset_path, folder_name)
        
        # Klasör içindeki tüm imza dosyalarını filtrele ve listele
        all_files = [f for f in os.listdir(person_directory) if f.lower().endswith(SUPPORTED_EXTENSIONS)]
        # Her klasörden sadece ilk 5 imzayı alacak şekilde sınırla
        target_files = all_files[:MAX_SIGNATURES_PER_PERSON]

        if not target_files:
            continue

        print(f"[PROCESSING] Folder: {folder_name} | Found {len(all_files)} images, importing top {len(target_files)}")

        for file_name in target_files:
            image_full_path = os.path.join(person_directory, file_name)
            
            try:
                # 1. Gerçek Yapay Zeka Modelimizden (ResNet50) 2048 boyutlu vektörü çıkarıyoruz
                vector = extract_vector_from_image(image_full_path)
                
                # 2. Qdrant için benzersiz bir Point ID (UUIDv4) üretiyoruz
                point_id = str(uuid.uuid4())
                
                # 3. Veritabanına yüklenecek veri yapısını hazırlıyoruz
                point = PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "name": folder_name, # Klasör adını (Örn: "001") veritabanında 'name' alanına yazıyoruz
                        "image_path": os.path.abspath(image_full_path),
                        "file_name": file_name
                    }
                )
                points_batch.append(point)
                total_saved_signatures += 1
                
                # Batch boyutuna ulaştıysak veritabanına toplu gönderim yapıyoruz
                if len(points_batch) >= BATCH_SIZE:
                    qdrant_client.upsert(
                        collection_name=COLLECTION_NAME,
                        wait=True,
                        points=points_batch
                    )
                    print(f"[DATABASE] Successfully upserted a batch of {len(points_batch)} signatures.")
                    points_batch.clear() # Listeyi boşalt
                    
            except Exception as e:
                print(f"[SKIP ERROR] Failed to process {image_full_path}: {str(e)}")

        total_processed_people += 1

    # Batch dışında kalan son verileri de veritabanına gönderiyoruz
    if points_batch:
        qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            wait=True,
            points=points_batch
        )
        print(f"[DATABASE] Successfully upserted final batch of {len(points_batch)} signatures.")

    print("-" * 60)
    print(f"[SUCCESS] Bulk Ingestion Process Completed Successfully!")
    print(f"[RESULT] Total Folders (People) Processed: {total_processed_people}")
    print(f"[RESULT] Total Signatures Saved to Qdrant: {total_saved_signatures}")


if __name__ == "__main__":
    run_bulk_ingestion(DATASET_PATH)