import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np

df = pd.read_csv("outputs/segmented_customers.csv")
FEATURES = ["age", "annual_income", "spending_score", "purchase_frequency", "avg_order_value"]
colors = cm.tab10(np.linspace(0, 0.4, df["segment"].nunique()))

# ── 1. PCA Scatter Plot ───────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
for seg, grp in df.groupby("segment"):
    label = grp["segment_label"].iloc[0]
    ax.scatter(grp["pca1"], grp["pca2"], label=label, alpha=0.6, s=30)
ax.set_title("Customer Segments (PCA 2-D View)")
ax.set_xlabel("PCA Component 1")
ax.set_ylabel("PCA Component 2")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/pca_segments.png", dpi=150)
plt.close()

# ── 2. Segment Size Distribution ─────────────────────────────────────────────
seg_counts = df.groupby("segment_label").size()
fig, ax = plt.subplots(figsize=(6, 4))
seg_counts.plot(kind="bar", ax=ax, color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
ax.set_title("Customer Count per Segment")
ax.set_xlabel("Segment")
ax.set_ylabel("Count")
ax.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig("outputs/segment_distribution.png", dpi=150)
plt.close()

# ── 3. Feature Comparison (Radar / Bar) ──────────────────────────────────────
profile = df.groupby("segment_label")[FEATURES].mean()
profile_norm = (profile - profile.min()) / (profile.max() - profile.min())  # normalize 0-1

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(FEATURES))
width = 0.2
for i, (seg, row) in enumerate(profile_norm.iterrows()):
    ax.bar(x + i * width, row.values, width, label=seg)
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(FEATURES, rotation=20)
ax.set_title("Normalized Feature Comparison by Segment")
ax.set_ylabel("Normalized Value (0–1)")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/feature_comparison.png", dpi=150)
plt.close()

# ── 4. Purchase Frequency vs Avg Order Value ─────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
for seg, grp in df.groupby("segment_label"):
    ax.scatter(grp["purchase_frequency"], grp["avg_order_value"], label=seg, alpha=0.5, s=25)
ax.set_title("Purchase Frequency vs Avg Order Value")
ax.set_xlabel("Purchase Frequency (per year)")
ax.set_ylabel("Avg Order Value ($)")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/purchase_patterns.png", dpi=150)
plt.close()

# ── 5. Gender & Region breakdown per segment ─────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
pd.crosstab(df["segment_label"], df["gender"]).plot(kind="bar", ax=axes[0])
axes[0].set_title("Gender Distribution by Segment")
axes[0].tick_params(axis="x", rotation=30)

pd.crosstab(df["segment_label"], df["region"]).plot(kind="bar", ax=axes[1])
axes[1].set_title("Region Distribution by Segment")
axes[1].tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.savefig("outputs/demographics_breakdown.png", dpi=150)
plt.close()

print("All visualizations saved to outputs/")
