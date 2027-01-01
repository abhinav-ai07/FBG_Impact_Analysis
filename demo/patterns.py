"""Project complete upload features onto the existing study's exploratory models."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from phase9_autoencoder import MultiDomainAutoencoder, load_and_prepare_data

PHASE9 = Path(__file__).resolve().parents[1] / "results/phase9"


class StudyReference:
    def __init__(self):
        # Reconstruct the training scaler using the original merge and feature order.
        frame, self.columns, _ = load_and_prepare_data()
        self.scaler = StandardScaler().fit(frame[self.columns].to_numpy())
        training = self.scaler.transform(frame[self.columns].to_numpy())
        loadings = pd.read_csv(PHASE9 / "pca/phase9_pca_loadings.csv", index_col=0)
        self.axes = loadings.loc[self.columns, ["PC1", "PC2"]].to_numpy()
        assignments = pd.read_csv(PHASE9 / "clustering/phase9_kmeans_results.csv")
        groups = np.array(json.loads(assignments.loc[assignments.K == 3, "Cluster_Labels"].item()))
        self.centers = np.stack([training[groups == i].mean(axis=0) for i in range(3)])
        self.model = MultiDomainAutoencoder()
        weights = PHASE9 / "autoencoder/phase9_autoencoder_model_weights.pt"
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.eval()

        embedding = pd.read_csv(PHASE9 / "umap/phase9_umap_complete_multidomain_coordinates.csv")
        self.umap = embedding[["Expert", "Material", "UMAP1", "UMAP2"]].to_dict("records")

    @torch.inference_mode()
    def project(self, features):
        row = np.array([[features[key] for key in self.columns]])
        if not np.isfinite(row).all():
            return None
        scaled = self.scaler.transform(row)
        pc = scaled @ self.axes
        contributions = scaled[0] * self.axes[:, 0]
        cluster = np.argmin(np.linalg.norm(scaled - self.centers, axis=1))
        data = torch.tensor(scaled, dtype=torch.float32)
        reconstructed, latent = self.model(data)
        return {
            "pc": pc[0].tolist(),
            "contributor": self.columns[int(np.argmax(abs(contributions)))],
            "cluster": int(cluster),
            "latent": latent[0].tolist(),
            "mse": float(torch.mean((data - reconstructed) ** 2)),
        }


@lru_cache(maxsize=1)
def reference():
    return StudyReference()
