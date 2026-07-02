import os
import shutil

# --- CONFIGURATION ---
# Veri setinin bulunduğu klasörün tam yolunu buraya yazın
# Örnek: "C:/Users/Native/Documents/dataset" veya projenin içindeyse "./dataset"
DATASET_PATH = "data\extract" 

# Silinmesini istediğimiz klasörlerin bitiş eki (Suffix)
TARGET_SUFFIX = "_forg"

def bulk_delete_forgery_folders(base_path: str, suffix: str):
    """
    Scans the given base path and safely deletes all directories 
    that end with the specified suffix.
    """
    if not os.path.exists(base_path):
        print(f"[ERROR] Path does not exist: {base_path}")
        return

    print(f"[INFO] Scanning started in: {os.path.abspath(base_path)}")
    deleted_folder_count = 0
    
    # Sadece ana klasörün içindeki ilk seviye klasörleri listele
    try:
        all_items = os.listdir(base_path)
    except Exception as e:
        print(f"[ERROR] Failed to read directory: {str(e)}")
        return

    for item in all_items:
        item_path = os.path.join(base_path, item)
        
        # Eğer bir klasörse ve ismi '_forg' ile bitiyorsa
        if os.path.isdir(item_path) and item.endswith(suffix):
            try:
                print(f"[DELETING] Removing folder: {item}")
                # Klasörü ve içindeki tüm dosyaları kalıcı olarak siler
                shutil.rmtree(item_path)
                deleted_folder_count += 1
            except Exception as e:
                print(f"[ERROR] Could not delete {item}: {str(e)}")

    print("-" * 50)
    print(f"[SUCCESS] Bulk deletion completed.")
    print(f"[RESULT] Total '{suffix}' folders removed: {deleted_folder_count}")

if __name__ == "__main__":
    # DİKKAT: Bu işlem kalıcıdır ve çöp kutusuna göndermez. 
    # Çalıştırmadan önce DATASET_PATH yolunun doğruluğundan emin olun.
    bulk_delete_forgery_folders(DATASET_PATH, TARGET_SUFFIX)