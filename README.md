# LiDAR 3D Point Cloud Classification: Supervised and Unsupervised Learning

This repository contains a compact, reproducible comparison of **supervised** and **unsupervised** learning strategies for classifying 3D LiDAR point clouds. It accompanies the project report by *Kosar Asadi* for the course *Advanced Laser Scanners: Processing and Applications* (2025). The implementation is in Python and relies on open-source libraries.

## What’s inside
- `unsupervised_classification.py`: clustering-based labeling using **K-Means** and **Spectral Clustering** over simple features (Z and intensity).
- `supervised_classification.py`: multi-class classification with **Random Forest**, **k-Nearest Neighbors**, and **Decision Tree**, including train/test evaluation (confusion matrix and classification report).
- `Data/`: put your LAS files here (e.g., `NewArea.las`, `TEST.las`, and class-specific subsets like `class1.las`…`class4.las`).

## Scientific overview
LiDAR point-cloud classification aims to assign semantic labels to 3D points (e.g., *sloped roof*, *flat roof*, *tree*, *ground*).  
We compare:
- **Unsupervised clustering** (no labels): discovers structure via feature similarity.  
  - **K-Means** minimizes within-cluster variance.  
  - **Spectral Clustering** leverages a graph Laplacian embedding to separate non-linearly separable clusters.
- **Supervised learning** (with labels): learns a decision function from annotated points.  
  - **Random Forest** aggregates many shallow trees for strong generalization.  
  - **kNN** assigns the majority class among neighbors in feature space.  
  - **Decision Tree** partitions features by information gain for interpretable rules.

The supervised pipeline evaluates performance using **confusion matrices** and **precision/recall/F1** scores, while unsupervised methods are typically assessed qualitatively or with external indices when ground truth exists.

## Data & expected layout
```
Supervised and unsupervised point cloud classification/
├── Data/
├── supervised_classification.py
└── unsupervised_classification.py
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
### Unsupervised
```bash
python unsupervised_classification.py
```
- Reads `Data/TEST.las`
- Extracts features (Z, intensity), scales to [0,1]
- Runs **K-Means** and **Spectral Clustering**
- Exports classified LAS: `unsupervisedKMeans.las`, `unsupervised_Spectral.las`

### Supervised
```bash
python supervised_classification.py
```
- Reads `Data/NewArea.las` and class subsets `class1.las`…`class4.las`
- Builds labeled samples for four semantic classes
- Trains **RandomForest**, **kNN**, **DecisionTree**
- Shows confusion matrices and classification reports
- Exports classified LAS: `supervised_RF.las`, `supervised_KNN.las`, `supervised_DT.las`

## Notes & gotchas
- **Units & scaling**: features are min–max scaled; you can extend features (e.g., normals, color indices) for better separation.
- **Class alignment**: labeled subsets must exactly match points present in `NewArea.las` to build correct labels.
- **Open3D viewers**: GUI windows may require desktop context; comment out `draw_geometries` in headless environments.

## Reproducibility
- Random seeds are fixed for clustering/classification where available.
- Requirements are pinned for consistent runs.

## References
- scikit-learn user guide (clustering, trees, neighbors, ensembles)  
- Open3D and laspy documentation

---
*Author: Kosar Asadi — 2025-08-08*
