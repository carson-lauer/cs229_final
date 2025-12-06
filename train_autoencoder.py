import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

class MelSpectrogramDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = Path(root_dir)
        self.files = sorted(self.root_dir.glob("*.pt"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        mel = torch.load(path)
        mel = mel.unsqueeze(0)
        return mel, path.stem                  

class ConvAutoencoder(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        
        # Input is in shape (1, 128, 86)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1), #-> (32, 64, 43)
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), #-> (64, 32, 22)
            nn.ReLU(),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), #-> (128, 16, 11)
            nn.ReLU(),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), #-> (256, 8, 5)
            nn.ReLU(),

        )

        # flatten → latent
        self.flatten = nn.Flatten()
        self.fc_enc = nn.Linear(256 * 8 * 5, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, 256 * 8 * 5)

        # ----- Decoder -----
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, output_padding=(0,1)),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1, output_padding=(0,1)),
            nn.ReLU(),

            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()                              # output in [0,1]
        )


    def encode(self, x):
        x = self.encoder(x)
        x = self.flatten(x)
        x = self.fc_enc(x)
        return x

    def decode(self, x):
        x = self.fc_dec(x)
        x = x.view(-1, 256, 8, 5)
        x = self.decoder(x)
        return x

    def forward(self, x):
        x = self.encode(x)
        x = self.decode(x)
        return x

if __name__ == "__main__":

    dataset = MelSpectrogramDataset("train_data_processed/")
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dim = 64
    model = ConvAutoencoder(latent_dim=dim).to(device)

    loss_function = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    n_epochs = 15

    regularized = True
    lambda_reg = 1e-4

    for epoch in range(n_epochs):
        model.train()
        running_loss = 0.0
        for imgs, _ in train_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)

            l2_fc = 0.0
            if regularized:
                for param in model.fc_enc.parameters():
                    l2_fc += torch.sum(param ** 2)

            loss = loss_function(outputs, imgs) + lambda_reg * l2_fc

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{n_epochs}], Loss: {running_loss/len(train_loader):.4f}")

    if regularized:
        torch.save(model, f"conv_aec_reg_dim{dim}.pth")
    else:
        torch.save(model, f"conv_aec_dim{dim}.pth")

