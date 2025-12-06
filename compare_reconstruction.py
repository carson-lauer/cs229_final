import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from train_autoencoder import ConvAutoencoder
from train_var_autoencoder import VariationalAutoencoder
import numpy as np

class MelSpectrogramDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = Path(root_dir)
        # Collect all .pt tensor files
        self.files = sorted(self.root_dir.glob("*.pt"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        mel = torch.load(path)                 # shape (n_mels, time_frames)
        mel = mel.unsqueeze(0)                 # add channel dim → (1, n_mels, time_frames)
        return mel, path.stem                  # (tensor, identifier)

if __name__ == "__main__":
    compare_dataset = MelSpectrogramDataset("comparison_data")

    compare_loader = DataLoader(compare_dataset, batch_size=1, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = torch.load("conv_aec_dim256.pth", weights_only=False)
    model.eval()

    def reconstruction_error(x):
        with torch.no_grad():
            out = model(x)
            return torch.mean((x - out)**2, dim=[1,2,3])

    with torch.no_grad():
        for sounds, _ in compare_loader:
            sounds = sounds.to(device)
            sounds_reconstructed, = model(sounds)
            fig = plt.figure()
            axes = fig.subplots(1, 2)
            axes[0].imshow(sounds[0].squeeze())
            axes[1].imshow(sounds_reconstructed[0].squeeze())
            plt.show()
