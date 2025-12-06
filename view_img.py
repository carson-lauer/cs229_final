import matplotlib.pyplot as plt
import torch

a = torch.load("train_data_processed/s2lam005_210521_2021-05-24_05-00_seg01.pt")

plt.imshow(a)
plt.show()
