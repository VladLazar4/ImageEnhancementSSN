import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import os
import yaml

from denoising import DenoisingNet
from enhancement import EnhancementNet
from artifacts_removal import ArtifactsRemovalNet

MODEL_PATH = "./models/ssn_complete.pth"
TEST_IMAGE = "../night_images/cabc9045-1b8282ba.jpg"
with open('parameters.yaml', 'r') as f:
    PARAMETERS = yaml.load(f, Loader=yaml.SafeLoader)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_denoise = DenoisingNet().to(device)
model_enhance = EnhancementNet().to(device)
model_artifacts = ArtifactsRemovalNet(n_channels=32, n_heads=2).to(device)

if not os.path.exists(MODEL_PATH):
    print(f"Eroare: Checkpoint-ul {MODEL_PATH} nu a fost găsit!")
    exit()

checkpoint = torch.load(MODEL_PATH, map_location=device)

model_denoise.load_state_dict(checkpoint['denoise'])
model_enhance.load_state_dict(checkpoint['enhance'])
model_artifacts.load_state_dict(checkpoint['artifacts'])

model_denoise.eval()
model_enhance.eval()
model_artifacts.eval()

transform = transforms.Compose([
    transforms.Resize((PARAMETERS['img_size'], PARAMETERS['img_size'])),
    transforms.ToTensor(),
])

image = Image.open(TEST_IMAGE).convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    denoised_img = model_denoise(input_tensor)
    
    enhanced_img, _ = model_enhance(denoised_img)
    
    final_output = model_artifacts(enhanced_img)

print(f"--- Stats ---")
print(f"Input Brightness (X): {input_tensor.mean().item():.4f}")
print(f"Output Brightness (R): {final_output.mean().item():.4f}")
print(f"Output Std: {final_output.std().item():.4f}")

def to_numpy(tensor):
    out = tensor.squeeze(0).cpu().numpy()
    return np.transpose(out, (1, 2, 0))

input_np = to_numpy(input_tensor)
denoised_np = to_numpy(denoised_img)
enhanced_np = to_numpy(enhanced_img)
final_np = to_numpy(final_output)

plt.figure(figsize=(20, 5))

plt.subplot(1, 4, 1)
plt.imshow(input_np)
plt.title("Original (X)")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(denoised_np)
plt.title("Denoised (C)")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(enhanced_np)
plt.title("Enhanced (E)")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(final_np)
plt.title("Final Result (R)")
plt.axis("off")

plt.tight_layout()
plt.show()