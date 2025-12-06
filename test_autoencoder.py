import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from train_autoencoder import ConvAutoencoder, MelSpectrogramDataset
import numpy as np

if __name__ == "__main__":

    test_dataset = MelSpectrogramDataset("test_data_processed")
    coastal_dataset = MelSpectrogramDataset("coastal_data_2_processed")

    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=True)
    coastal_loader = DataLoader(coastal_dataset, batch_size=32, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = torch.load("conv_aec_dim64.pth", weights_only=False)
    model.eval()

    def reconstruction_error(x):
        with torch.no_grad():
            out = model(x)
            return torch.mean((x - out)**2, dim=[1,2,3])

    with torch.no_grad():
        sounds, _ = next(iter(test_loader))
        sounds = sounds.to(device)
        sounds_reconstructed = model(sounds)
        input_names = ['sounds']
        output_names = ['sounds_reconstructed']

    with torch.no_grad():
        sounds, _ = next(iter(test_loader))
        sounds = sounds.to(device)
        errors = reconstruction_error(sounds)
        threshold = errors.mean() + 3 * errors.std()
        print("Threshold:", threshold.item())

    recon_errors = []
    for sounds, names in test_loader:
        sounds = sounds.to(device)
        err = reconstruction_error(sounds)
        recon_errors.extend(zip(names, err.cpu().numpy()))

    errors = np.array([e for _, e in recon_errors])
    plt.hist(errors, bins=50)
    plt.xlabel("Reconstruction Error (MSE)")
    plt.ylabel("Number of Segments")
    plt.title("Autoencoder Reconstruction Errors")
    plt.show()

    threshold = errors.mean() + 2.5 * errors.std()
    print("Threshold:", threshold.item())

    anomaly = errors > threshold
    print(f"Found {anomaly.sum()} anomalies out of {len(anomaly)}")

    recon_errors.sort(key=lambda x: x[1], reverse=True)

    print("Top 10 high-error segments (with segment IDs):")
    for name, err in recon_errors[:(anomaly.sum())]:
        print(f"{name} -> {err:.4f}")



