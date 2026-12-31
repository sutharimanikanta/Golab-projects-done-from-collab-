# Golab

## Technical Project Knowledge

### Q1. Architecture & Workflow

Golab is a collection of Google Colab machine-learning notebooks rather than
one deployed application. It contains brain-tumor and breast-cancer
classification experiments.

The brain-tumor notebook clones an external 8,610-image dataset, splits 7,749
training and 861 test images, attempts image-array creation and TensorFlow CNN
training. The breast-cancer notebook loads the 569-row UCI Wisconsin dataset,
performs exploratory analysis and trains/evaluates a classic ML workflow.

### Q2. Technical Decisions

Python, NumPy, Pandas, Seaborn/Matplotlib and TensorFlow/scikit-learn-style
analysis are used. Colab and T4 GPU configuration make notebooks reproducible
in a hosted notebook environment.

The brain-tumor experiment uses image loading and a TensorFlow CNN. The
breast-cancer experiment uses tabular 30-feature medical data.

### Q3. Core Implementation & Engineering

The brain-tumor notebook contains dataset cloning, image loading, train/test
splitting, array preparation and CNN layers. It also records a NumPy
inhomogeneous-array `ValueError` during execution.

The breast-cancer notebook reports 357 benign and 212 malignant cases, loads
the UCI data through `ucimlrepo`, and contains exploratory and model-analysis
cells.

### Q4. Challenges & Debugging

The brain-tumor notebook needs standardized image dimensions and safe array
construction before model training.

Limitations include:

- Notebooks are not packageized applications.
- Colab paths and external datasets are required.
- No reproducible test suite or final model metrics were verified.
- Some training or preprocessing outputs are incomplete or failed.

### Q5. Evaluation & Improvements

No final unified accuracy table was verified across both notebooks.

Potential improvements:

- Normalize image dimensions before NumPy array conversion.
- Add train/validation/test split and confusion-matrix metrics.
- Add deterministic preprocessing and model checkpoints.
- Add data/version manifests and notebook tests.