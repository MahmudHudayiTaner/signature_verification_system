import os
import torch

# --- DIRECTORY AND STORAGE CONFIGURATIONS ---
# Qdrant veritabanının lokal disk kütüphanesinin kaydedileceği klasör yolu
DB_PATH = "./local_signature_database"

# Sisteme API üzerinden tekil yüklenen orijinal imzaların tutulacağı klasör yolu
IMAGE_STORAGE_PATH = "./stored_signatures"

# Gerekli depolama klasörlerinin lokal diskte otomatik oluşturulmasını sağlıyoruz
os.makedirs(IMAGE_STORAGE_PATH, exist_ok=True)

# --- QDRANT VECTOR DATABASE CONFIGURATIONS ---
# Vektör veritabanında imzaların tutulacağı koleksiyon (tablo) adı
COLLECTION_NAME = "signatures"

# ResNet50 modeli son katmanda bize 2048 boyutlu bir sayı dizisi (özellik vektörü) üretir.
# Bu yüzden Qdrant koleksiyon genişliğini 2048 olarak sabitliyoruz.
VECTOR_SIZE = 2048  

# --- HARDWARE CONFIGURATION ---
# Bilgisayarda NVIDIA ekran kartı (CUDA) sürücüsü varsa yapay zeka modelini GPU üzerinde çalıştır,
# Yoksa işlemci (CPU) üzerinden devam et. Bu sayede model lokalde maksimum hızda çalışır.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")