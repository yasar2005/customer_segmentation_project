# Customer Segmentation Project

Segment customers based on **behavioral and demographic** data using KMeans clustering.

## Features Used
| Feature | Type |
|---|---|
| Age | Demographic |
| Annual Income | Demographic |
| Spending Score | Behavioral |
| Purchase Frequency | Behavioral |
| Avg Order Value | Behavioral |

## Segments Identified
| Segment | Description |
|---|---|
| High Spenders | High spending score, frequent buyers |
| Low Spenders | Low engagement, infrequent purchases |
| High Income | Wealthy customers, moderate spending |
| Budget Shoppers | Lower income, value-driven purchases |
| Mid-Tier | Average across all metrics |

## Project Structure
```
├── data/
│   ├── generate_data.py      # Generates synthetic customer dataset
│   └── customers.csv         # Generated dataset (after running generate_data.py)
├── outputs/                  # All charts and segmented CSV saved here
├── segmentation.py           # Preprocessing + KMeans clustering
├── visualize.py              # All visualizations
├── requirements.txt
└── README.md
```

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate dataset
python data/generate_data.py

# 3. Run clustering
python segmentation.py

# 4. Generate visualizations
python visualize.py
```

## Outputs
- `outputs/elbow_curve.png` — Optimal K selection
- `outputs/pca_segments.png` — 2-D cluster visualization
- `outputs/segment_distribution.png` — Customer count per segment
- `outputs/feature_comparison.png` — Normalized feature comparison
- `outputs/purchase_patterns.png` — Purchase frequency vs order value
- `outputs/demographics_breakdown.png` — Gender & region per segment
- `outputs/segmented_customers.csv` — Full dataset with segment labels

## Tech Stack
- Python, scikit-learn (KMeans, PCA, StandardScaler), pandas, matplotlib
