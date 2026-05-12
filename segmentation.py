import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv("data/customers.csv")

FEATURES = ["age", "annual_income", "spending_score", "purchase_frequency", "avg_order_value"]

X = df[FEATURES].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── Elbow Method ──────────────────────────────────────────────────────────────
inertias = []
K_range = range(2, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(7, 4))
plt.plot(K_range, inertias, marker="o")
plt.title("Elbow Method — Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.tight_layout()
plt.savefig("outputs/elbow_curve.png", dpi=150)
plt.close()
print("Elbow curve saved.")

# ── KMeans Clustering (K=4) ───────────────────────────────────────────────────
K = 4
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
df["segment"] = kmeans.fit_predict(X_scaled)

# ── Segment Profiles ──────────────────────────────────────────────────────────
profile = df.groupby("segment")[FEATURES].mean().round(2)
profile["count"] = df.groupby("segment").size()

# Label segments based on spending score & income
labels = {
    profile["spending_score"].idxmax(): "High Spenders",
    profile["spending_score"].idxmin(): "Low Spenders",
    profile["annual_income"].idxmax(): "High Income",
    profile["annual_income"].idxmin(): "Budget Shoppers",
}
df["segment_label"] = df["segment"].map(labels).fillna("Mid-Tier")
profile["label"] = profile.index.map(labels).fillna("Mid-Tier")

print("\nSegment Profiles:")
print(profile.to_string())

# ── PCA for 2-D visualization ─────────────────────────────────────────────────
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
df["pca1"] = X_pca[:, 0]
df["pca2"] = X_pca[:, 1]

df.to_csv("outputs/segmented_customers.csv", index=False)
print("\nSegmented data saved to outputs/segmented_customers.csv")
