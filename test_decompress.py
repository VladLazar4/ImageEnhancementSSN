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

MODEL_PATH1 = "./models/ssn_complete_enhance.pth"
MODEL_PATH2 = "./models/ssn_complete_decompressed.pth"
# MODEL_PATH = "./models/ssn_enhance_only_epoch_21.pth"
TEST_IMAGE = "../night_images/cabc9045-1b8282ba.jpg"
# TEST_IMAGE = "../night_images/cb8a7be4-fcfd3acb.jpg"
with open('parameters.yaml', 'r') as f:
    PARAMETERS = yaml.load(f, Loader=yaml.SafeLoader)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_denoise = DenoisingNet().to(device)
model_enhance = EnhancementNet().to(device)
model_artifacts = ArtifactsRemovalNet(n_channels=32, n_heads=2).to(device)

if not os.path.exists(MODEL_PATH1):
    print(f"Eroare: Checkpoint-ul {MODEL_PATH1} nu a fost gasit!")
    exit()
    
if not os.path.exists(MODEL_PATH2):
    print(f"Eroare: Checkpoint-ul {MODEL_PATH2} nu a fost gasit!")
    exit()

checkpoint1 = torch.load(MODEL_PATH1, map_location=device)
checkpoint2 = torch.load(MODEL_PATH2, map_location=device)

model_denoise.load_state_dict(checkpoint1['denoise'])
model_enhance.load_state_dict(checkpoint1['enhance'])
model_artifacts.load_state_dict(checkpoint2['artifacts'])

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
print(f"Output Brightness (R): {enhanced_img.mean().item():.4f}")
print(f"Output Std: {enhanced_img.std().item():.4f}")

def to_numpy(tensor):
    out = tensor.squeeze(0).cpu().numpy()
    return np.transpose(out, (1, 2, 0))

input_np = to_numpy(input_tensor)
denoised_np = to_numpy(denoised_img)
enhanced_np = to_numpy(enhanced_img)
final_np = to_numpy(final_output)

plt.figure(figsize=(20, 8))

plt.subplot(2, 3, 1)
plt.imshow(input_np)
plt.title("Original (X)")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(denoised_np)
plt.title("Denoised (C)")
plt.axis("off")

noise_map = input_np - denoised_np
noise_viz = (noise_map - noise_map.min()) / (noise_map.max() - noise_map.min())

plt.subplot(2, 3, 3)
plt.imshow(noise_viz)
plt.title("Noise map (X - C)")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(enhanced_np)
plt.title("Enhanced (E)")
plt.axis("off")

# noise_map = denoised_np - enhanced_np
# noise_viz = (noise_map - noise_map.min()) / (noise_map.max() - noise_map.min())

# plt.subplot(2, 3, 5)
# plt.imshow(noise_viz)
# plt.title("C - E")
# plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(final_np)
plt.title("Final Result (R)")
plt.axis("off")

plt.tight_layout()
plt.show()