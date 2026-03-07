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

# def jpeg_compression_batch(x, quality_range=(8, 18)):
#     outputs = []
#     for img in x:
#         quality = torch.randint(quality_range[0], quality_range[1] + 1, (1,)).item()
#         x_pil = transforms.ToPILImage()(img.cpu())
#         buffer = io.BytesIO()
#         x_pil.save(buffer, format="JPEG", quality=quality)
#         y_pil = Image.open(buffer)
#         y_tensor = transforms.ToTensor()(y_pil)
#         outputs.append(y_tensor)
#     return torch.stack(outputs).to(x.device)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Device: {device}")

    model_denoise = DenoisingNet(n_channels=PARAMETERS['networks']['n_channels']).to(device)
    model_enhance = EnhancementNet(n_channels=PARAMETERS['networks']['n_channels'], n_heads=PARAMETERS['networks']['n_heads']).to(device)
    # model_artifacts = ArtifactsRemovalNet().to(device)

    criterion_denoise = DenoiseLoss(mu=PARAMETERS['loss_functions']['mu'], w_smo=PARAMETERS['loss_functions']['w_smo']).to(device)
    criterion_enhance = EnhancementLoss(patch_size=PARAMETERS['loss_functions']['patch_size'],
                                        target_exposure=PARAMETERS['loss_functions']['target_exposure'],
                                        w_exp=PARAMETERS['loss_functions']['w_exp'],
                                        w_color=PARAMETERS['loss_functions']['w_color'],
                                        w_loe=PARAMETERS['loss_functions']['w_loe'],
                                        w_tv=PARAMETERS['loss_functions']['w_tv'],
                                        no_pixels=PARAMETERS['loss_functions']['no_pixels']).to(device)
    # criterion_decompress = ArtifactsRemovalNetLoss().to(device)

    optimizer = optim.Adam(
        list(model_denoise.parameters()) +
        list(model_enhance.parameters()),
        # list(model_artifacts.parameters()),
        lr=PARAMETERS['lr_optimizer']
    )

    transform = transforms.Compose([
        transforms.Resize((PARAMETERS['img_size'], PARAMETERS['img_size'])),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
    ])

    dataset = NightDataset(TRAIN_IMAGES_DIR, transform=transform)
    train_loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=4)

    losses = []
    losses_d = []
    losses_e = []
    losses_dec = []
    brightness = []
    phi_mean_list = []
    phi_std_list = []

    max_it = PARAMETERS['max_it']
    # num_epochs = max_it // len(dataset)
    num_epochs = 10
    print(f"No of epochs: {num_epochs}")

    for epoch in range(num_epochs):

        model_denoise.train()
        model_enhance.train()
        # model_artifacts.train()

        for i, input_img in enumerate(train_loader):

            X = input_img.to(device)
            # print(type(PARAMETERS['networks']['n_channels']))
            if torch.isnan(X).any() or torch.isinf(X).any():
                print("Input data contains NaN!")

            C = model_denoise(X)

            E, A = model_enhance(C)

            # Y = jpeg_compression_batch(X)
            # Z = model_artifacts(Y)

            loss_d, l_rec, l_smooth = criterion_denoise(C, X)
            loss_e = criterion_enhance(E, C, A)
            loss_dec = 0
            # loss_dec = criterion_decompress(Z, X)

            total_loss = loss_d + loss_e + loss_dec

            optimizer.zero_grad()
            loss_d.backward()
            optimizer.step()

        losses.append(total_loss.item())
        losses_d.append(loss_d.item())
        losses_e.append(loss_e.item())
        # losses_dec.append(loss_dec.item())
        brightness.append(E.mean().item())
        phi_mean_list.append(A.mean().item())
        phi_std_list.append(A.std().item())

        print(f"Epoch {epoch} | Loss denoise: {loss_d.item():.4f} | Loss enhancement: {loss_e.item():.4f}") # l_rec: {l_rec.item():.4f}, l_smooth: {l_smooth.item():.4f}

        if not(epoch % 10):
            torch.save({
                'denoise': model_denoise.state_dict(),
                'enhance': model_enhance.state_dict(),
                # 'artifacts': model_artifacts.state_dict()
            }, f'./models/ssn_epoch_{epoch}.pth')

    torch.save({
        'denoise': model_denoise.state_dict(),
        'enhance': model_enhance.state_dict(),
        # 'artifacts': model_artifacts.state_dict()
    }, './models/ssn_complete_denoise.pth')

    epochs = range(len(losses))


    save_plot(epochs, losses, "Loss", "./models/loss.png")
    save_plot(epochs, losses_d, "Loss denoise", "./models/loss_denoise.png")
    save_plot(epochs, losses_e, "Loss enhancement", "./models/loss_enhancement.png")
    # save_plot(epochs, losses_dec, "Loss decompress", "./models/loss_decompress.png")
    save_plot(epochs, brightness, "Brightness", "./models/brightness.png")
    save_plot(epochs, phi_mean_list, "Phi mean list", "./models/phi_mean_list.png")
    save_plot(epochs, phi_std_list, "Phi std list", "./models/phi_std_list.png")

if __name__ == "__main__":
    main()