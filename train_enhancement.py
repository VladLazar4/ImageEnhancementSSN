import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import torch.nn.functional as F
from torch.utils.data import Dataset
import matplotlib.pyplot as plt

import os
import glob
from PIL import Image
import io
import yaml

from denoising import DenoisingNet, DenoiseLoss
from enhancement import EnhancementNet, EnhancementLoss
from artifacts_removal import ArtifactsRemovalNet, ArtifactsRemovalNetLoss

TRAIN_IMAGES_DIR = "../night_images/train"
MODEL_PATH = "./models/ssn_complete_denoise.pth"

with open('parameters.yaml', 'r') as f:
    PARAMETERS = yaml.load(f, Loader=yaml.SafeLoader)

def save_plot(x, y, title, filename):
    plt.figure()
    plt.plot(x, y)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(title)
    plt.savefig(filename, dpi=300)
    plt.close()

class NightDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.image_paths = glob.glob(os.path.join(root_dir, "*.jpg"))
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model_denoise = DenoisingNet(n_channels=PARAMETERS['networks']['n_channels']).to(device)
    
    if os.path.exists(MODEL_PATH):
        checkpoint = torch.load(MODEL_PATH, map_location=device)
        model_denoise.load_state_dict(checkpoint['denoise'])
        print(f"Denoise model loaded successfully from {MODEL_PATH}")
    else:
        print(f"Error: File not found {MODEL_PATH}")
        return

    model_denoise.eval()
    for param in model_denoise.parameters():
        param.requires_grad = False

    model_enhance = EnhancementNet(n_channels=PARAMETERS['networks']['n_channels'], 
                                   n_heads=PARAMETERS['networks']['n_heads']).to(device)
    
    criterion_enhance = EnhancementLoss(patch_size=PARAMETERS['loss_functions']['patch_size'],
                                        target_exposure=PARAMETERS['loss_functions']['target_exposure'],
                                        w_exp=PARAMETERS['loss_functions']['w_exp'],
                                        w_color=PARAMETERS['loss_functions']['w_color'],
                                        w_loe=PARAMETERS['loss_functions']['w_loe'],
                                        w_tv=PARAMETERS['loss_functions']['w_tv'],
                                        no_pixels=PARAMETERS['loss_functions']['no_pixels']).to(device)

    optimizer = optim.Adam(model_enhance.parameters(), lr=PARAMETERS['lr_optimizer'])

    transform = transforms.Compose([
        transforms.Resize((PARAMETERS['img_size'], PARAMETERS['img_size'])),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
    ])

    dataset = NightDataset(TRAIN_IMAGES_DIR, transform=transform)
    train_loader = DataLoader(dataset, batch_size=PARAMETERS.get('batch_size', 2), shuffle=True, num_workers=4)

    losses_e = []
    brightness = []
    phi_mean_list = []
    phi_std_list = []

    num_epochs = 10
    print(f"No of epochs: {num_epochs}")

    for epoch in range(num_epochs):
        model_enhance.train()
        epoch_loss_e = 0

        for i, input_img in enumerate(train_loader):
            X = input_img.to(device)
            
            if torch.isnan(X).any() or torch.isinf(X).any():
                continue

            with torch.no_grad():
                C = model_denoise(X)

            E, A = model_enhance(C)
            loss_e = criterion_enhance(E, C, A)

            optimizer.zero_grad()
            loss_e.backward()
            optimizer.step()

            epoch_loss_e += loss_e.item()

            if i % 50 == 0:
                print(f"A values - Min: {A.min().item():.4f}, Max: {A.max().item():.4f}, Mean: {A.mean().item():.4f}")

        avg_loss_e = epoch_loss_e / len(train_loader)
        losses_e.append(avg_loss_e)
        brightness.append(E.mean().item())
        phi_mean_list.append(A.mean().item())
        phi_std_list.append(A.std().item())

        print(f"Epoch {epoch} | Loss enhancement: {avg_loss_e:.4f} | Brightness: {E.mean().item():.4f}")

        if not(epoch % 10):
            torch.save({
                'denoise': model_denoise.state_dict(),
                'enhance': model_enhance.state_dict(),
            }, f'./models/ssn_enhance_only_epoch_{epoch+1}.pth')

    torch.save({
        'denoise': model_denoise.state_dict(),
        'enhance': model_enhance.state_dict(),
    }, './models/ssn_complete_enhance.pth')

    epochs_range = range(len(losses_e))
    save_plot(epochs_range, losses_e, "Loss enhancement", "./models/loss_enhancement.png")
    save_plot(epochs_range, brightness, "Brightness", "./models/brightness.png")
    save_plot(epochs_range, phi_mean_list, "Phi mean list", "./models/phi_mean_list.png")
    save_plot(epochs_range, phi_std_list, "Phi std list", "./models/phi_std_list.png")

if __name__ == "__main__":
    main()