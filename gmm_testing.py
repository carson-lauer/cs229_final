import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from train_autoencoder import MelSpectrogramDataset
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from matplotlib.patches import Ellipse


freq_bins = [4, 16, 32, 64, 100]
k = 5

if __name__ == "__main__":
    # We aren't really using torch here but our data is stored in torch files
    train_dataset = MelSpectrogramDataset("train_data_processed")
    test_dataset = MelSpectrogramDataset("test_data_processed")
    train_loader = DataLoader(train_dataset, shuffle=True)
    test_loader = DataLoader(test_dataset, shuffle=True)

    feature_vectors = []

    for mel, _ in iter(train_loader):
        mel = mel.numpy()
        mel = mel.squeeze()
        mel_features = mel[freq_bins, :].mean(axis=1)
        feature_vectors.append(mel_features)

    feature_vectors = np.array(feature_vectors)
    print(feature_vectors.shape)

    gmm = GaussianMixture(n_components=k)
    gmm.fit(feature_vectors)

    test_vectors = []
    names = []
    for mel, name in iter(test_loader):
        mel = mel.numpy()
        mel = mel.squeeze()
        mel_features = mel[freq_bins, :].mean(axis=1)
        names.append(name)
        test_vectors.append(mel_features)

    names = np.array(names)
    test_vectors = np.array(test_vectors)

    # Gives the negative log likelihood
    scores = -gmm.score_samples(test_vectors)

    # We can consider the top 5% to be anomalous
    threshold = np.percentile(scores, 95)
    anomalies= scores > threshold

    ordering = np.argsort(-scores)
    anomalies =  anomalies[ordering]
    scores = scores[ordering]
    names = names[ordering]

    n_anomalies = anomalies.sum()
    print(f"Found {n_anomalies} anomalies")
    print(names[:n_anomalies])
    print(scores[:n_anomalies])
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from matplotlib.patches import Ellipse

    X = test_vectors  # n, len(freq_bins))

    labels = gmm.predict(X)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    def draw_ellipse(mean, cov, ax, **kwargs):
        # Eigen-decompose
        U, s, _ = np.linalg.svd(cov)
        angle = np.degrees(np.arctan2(U[1, 0], U[0, 0]))
        z_val = 3
        width, height = 2 * np.sqrt(s) * z_val  # z_val std-dev ellipse
        ell = Ellipse(xy=mean, width=width, height=height, angle=angle, **kwargs)
        ax.add_patch(ell)

    means_pca = pca.transform(gmm.means_)
    covs_pca = np.array([
        pca.components_ @ cov @ pca.components_.T
        for cov in gmm.covariances_
    ])

    # Plot
    fig, ax = plt.subplots(figsize=(6, 6))

    scatter = ax.scatter(
        X_pca[ordering][~anomalies][:, 0], X_pca[ordering][~anomalies][:, 1], 
         s=10,
    )
    scatter = ax.scatter(
        X_pca[ordering][anomalies][:, 0], X_pca[ordering][anomalies][:, 1], 
        c="red", s=10,
    )

    for mean, cov in zip(means_pca, covs_pca):
        draw_ellipse(mean, cov, ax, alpha=0.25, edgecolor='k')

    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title("GMM Clusters in PCA Space")

    plt.show()

