import os
import numpy as np
from PIL import Image
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from config import DEVICE

# Lokal model dosyasının yolu
MODEL_PATH = "./models/resnet50_local.pth"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Lokal model dosyası bulunamadı: {MODEL_PATH}. "
        "Lütfen önce internet bağlantınız varken model ağırlıklarını indirin."
    )

# 1. Boş bir ResNet50 mimarisi oluşturuyoruz (weights=None diyerek internete gitmesini engelliyoruz)
resnet_model = models.resnet50(weights=None)

# 2. Lokal diskteki ağırlık kütüphanesini (state_dict) yüklüyoruz
# map_location=DEVICE ile modelin GPU veya CPU'ya uyumlu yüklenmesini sağlıyoruz
state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
resnet_model.load_state_dict(state_dict)

# 3. Modeli sadece özellik çıkarıcı (Feature Extractor) olarak yapılandırıyoruz
resnet_model.fc = torch.nn.Identity()  # Sınıflandırma katmanını boşa çıkar
resnet_model.to(DEVICE)
resnet_model.eval()                    # Değerlendirme (Inference) moduna al

# Signature Image Transform Pipeline (Değişmedi)
signature_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406], 
        std=[0.229, 0.224, 0.225]
    )
])

def extract_vector_from_image(image_path: str) -> list:
    """
    Loads an image, passes it through the completely LOCAL ResNet50, 
    normalizes the vector and returns it as a list.
    """
    try:
        img = Image.open(image_path).convert('RGB')
        tensor = signature_transforms(img).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            features = resnet_model(tensor)
            
        vector = features.squeeze().cpu().numpy()
        vector = vector / np.linalg.norm(vector)  # L2 Normalization for Cosine Similarity
        
        return vector.tolist()
    except Exception as e:
        raise RuntimeError(f"AI model failed to extract features: {str(e)}")