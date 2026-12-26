# Face Recognition with Support Vector Machines

**A classical computer-vision experiment using block-mean features and a multiclass SVM on the ORL face benchmark.**

This project explores how simple handcrafted image features can support closed-set face identification. The original MATLAB experiment is modernized and accompanied by a reproducible Python implementation, tests, and evaluation artifacts.

## Overview

The ORL (Olivetti Research Laboratory) dataset contains 400 grayscale facial images from 40 subjects, with 10 images per subject. The images are aligned and captured under relatively controlled conditions.

The pipeline:

1. Resize each image to 128 × 128 pixels.
2. Partition it into non-overlapping 8 × 8 blocks.
3. Compute each block's mean intensity and normalize the resulting 256-dimensional vector within the image.
4. Train a one-vs-rest linear support vector machine using seven images per subject.
5. Predict the identity of each of the three held-out images per subject.

The SVM learns its own intercept, so an additional constant bias feature is unnecessary.

## Results

Reference Python experiment: linear kernel, C = 1.0, seed = 42, stratified 70/30 train/test split.

| Metric | Result |
| --- | ---: |
| Test accuracy | **98.33%** (118/120) |
| Macro precision | 98.75% |
| Macro recall | 98.33% |
| Macro F1 | 98.29% |
| Five-fold CV accuracy (training subset only) | 96.07% ± 2.62 percentage points |

The five-fold standard deviation describes variation across the training folds, not a confidence interval. The held-out test images are excluded from both model fitting and cross-validation. These are measured reference results for the stated configuration, not a claim about unseen identities or real-world deployment.

![Test confusion matrix: true subjects on rows, predicted subjects on columns.](results/reference/confusion_matrix.png)

The full [metrics](results/reference/metrics.json), [predictions](results/reference/predictions.csv), [confusion counts](results/reference/confusion_matrix.csv) and [per-class classification report](results/reference/classification_report.txt) are included for inspection. The confusion matrix CSV is ordered by subject ID 1–40 on both axes.

## Run with Python

Python 3.10 or later is recommended. The supplied reference experiment was verified on Python 3.12.16; exact package versions are recorded in the metrics JSON.

Clone the repository:

```bash
git clone https://github.com/saeid436/SVM-Face-Recognition.git
cd SVM-Face-Recognition
python -m venv .venv
```

Activate the virtual environment using the command for your system:

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Train, evaluate and create the report:

```bash
python -m face_svm --cv-folds 5
```

The output directory, `outputs/`, contains the metrics JSON, predictions CSV, confusion matrix in CSV and PNG formats, and per-class classification report. The default output directory is ignored by Git.

For custom experiments:

```bash
python -m face_svm --kernel rbf --c 1.0 --seed 42 --output-dir outputs/rbf
python -m face_svm --help
```

Configuration alternatives are not tuned against the reference test set. If selecting a model or parameters, use the training cross-validation results and reserve the held-out set for final evaluation.

### Tests

```bash
python -m unittest discover -s tests -v
```

The test suite covers block ordering, constant-image normalization, feature dimensionality, invalid parameters, incomplete data handling, reproducible stratified splits and the full 400-image experiment. The included GitHub Actions workflow is configured to execute the tests on pushes and pull requests.

## Run with MATLAB

The modernized MATLAB implementation uses `fitcecoc` and `templateSVM`, replacing the legacy binary SVM APIs. It requires MATLAB with the **Image Processing Toolbox** and **Statistics and Machine Learning Toolbox**.

Open MATLAB in the repository root and run:

```matlab
results = SVM();
disp(results.accuracy)
confusionchart(results.confusionMatrix);
```

Alternatively:

```matlab
results = SVM('ORL', 42);
```

The MATLAB code uses the same 128 × 128 resize, 8 × 8 block features, linear one-vs-all SVM and per-subject 7/3 split. MATLAB and Python use different random generators, resizing implementations and multiclass decoding; their numeric results need not match. The MATLAB implementation has been reviewed but has not been executed in a MATLAB runtime during this update. The reported reference numbers were measured with Python.

## Repository layout

```text
SVM-Face-Recognition/
├── ORL/                    # Existing benchmark data and attribution
├── face_svm/               # Python feature extraction, loader, training and CLI
├── tests/                  # Unit and integration tests
├── results/
│   └── reference/          # Verified Python evaluation artifacts
├── legacy/
│   └── fft_exploration.m   # Archived experiment, not part of the pipeline
├── BlockMean.m             # MATLAB block-mean features
├── SVM.m                   # MATLAB training and evaluation
├── requirements.txt
└── README.md
```

## Limitations and responsible use

- This is **closed-set identification**: the same 40 identities occur in training and test sets, with different images. It does not recognize, verify or reject previously unseen individuals.
- The dataset is small and controlled, and the square resize changes the original image aspect ratio. Performance is not representative of uncontrolled camera footage, diverse populations or real-world biometric systems.
- The project is an educational benchmark, not an access-control, surveillance, or production identity-verification system.
- Results may vary slightly with package versions and preprocessing implementations.

## Dataset and attribution

The original images and dataset notice are retained from the existing repository in [ORL/README](ORL/README). Credit belongs to the **Olivetti Research Laboratory**. The dataset is also [available on Kaggle](https://www.kaggle.com/datasets/tavarez/the-orl-database-for-training-and-testing).

Reference:

F. Samaria and A. Harter, “Parameterisation of a stochastic model for human face identification,” *2nd IEEE Workshop on Applications of Computer Vision*, 1994.

The repository does not provide an explicit software license. Check applicable code and dataset permissions before redistribution or reuse beyond this benchmark.

## Author

Saeid Moradi — [GitHub](https://github.com/saeid436) · [Portfolio](https://saeid436.github.io/)
