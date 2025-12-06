import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from train_var_autoencoder import VariationalAutoencoder, MelSpectrogramDataset
import numpy as np

if __name__ == "__main__":

    test_dataset = MelSpectrogramDataset("test_data_processed")
    coastal_dataset = MelSpectrogramDataset("test_data_processed")

    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=True)
    coastal_loader = DataLoader(coastal_dataset, batch_size=32, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = torch.load("conv_var_aec_dim64.pth", weights_only=False)
    model.eval()

    def vae_loss(outputs, inputs, mu, logvar, beta=1.0):
        reconstruction_loss = ((outputs - inputs) ** 2).view(inputs.size(0), -1).mean(dim=1)
        kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        loss = reconstruction_loss + beta * kl_div
        return loss, reconstruction_loss, kl_div

    def reconstruction_error(x):
        with torch.no_grad():
            out, mu, logvar = model(x)
            loss, _, _ = vae_loss(out, x, mu, logvar)
            return loss

    with torch.no_grad():
        sounds, _ = next(iter(test_loader))
        sounds = sounds.to(device)
        sounds_reconstructed = model(sounds)
        input_names = ['sounds']
        output_names = ['sounds_reconstructed']
        # torch.onnx.export(model, (sounds,), 'cae.onnx', input_names=input_names, output_names=output_names)

    with torch.no_grad():
        sounds, _ = next(iter(test_loader))
        sounds = sounds.to(device)
        errors = reconstruction_error(sounds)
        threshold = errors.mean() + 3 * errors.std()
        print("Threshold:", threshold.item())

    recon_errors = []
    for sounds, names in coastal_loader:
        sounds = sounds.to(device)
        err = reconstruction_error(sounds)
        recon_errors.extend(zip(names, err.cpu().numpy()))

    errors = np.array([e for _, e in recon_errors])
    plt.hist(errors, bins=50, color='salmon', edgecolor='black')
    plt.xlabel("Reconstruction Error (MSE)")
    plt.ylabel("Number of Segments")
    plt.title("Autoencoder Reconstruction Errors")
    plt.show()

    threshold = errors.mean() + 3 * errors.std()
    print("Threshold:", threshold.item())

    anomaly = errors > threshold
    print("Anomaulous sound bytes:", anomaly.sum().item(), "/", len(anomaly))

    recon_errors.sort(key=lambda x: x[1], reverse=True)

    print("Top 10 high-error segments (with segment IDs):")
    for name, err in recon_errors[:170]:
        print(f"{name} -> {err:.4f}")



