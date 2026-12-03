# SWMEF

Core implementation for *Support-weighted multilag evidence fusion for steganalysis of short compressed speech at low embedding rates*.

SWMEF combines support-weighted local codeword counts, common and difference frequency scores, and three-time evidence into 68 features. A linear SVM scores each segment.

## Install

With Python 3.12 in a virtual environment, run

```sh
git clone https://github.com/GAOFeipeng/SWMEF.git
cd SWMEF
python -m pip install -r requirements.txt
```

## Run

Supply five NumPy files with the names used below. Each contains decoded G.723.1 codeword indices as integers in `[0, 255]`, with shape `(segments, frames, 3)` and the three channels in codec order. Use the first `T` frames of each clip, with `T >= 5` for the four-frame lag. Fit a detector for one language, QIM scheme, embedding rate and duration at a time. Keep clip identities disjoint across the reference set `P`, classifier-fitting set `F` and query set.

```python
import numpy as np
from features import fit_reference, extract_features
from model import fit_classifier

reference = fit_reference(np.load("P_cover.npy"), np.load("P_stego.npy"))
detector = fit_classifier(
    extract_features(reference, np.load("F_cover.npy")),
    extract_features(reference, np.load("F_stego.npy")),
)

features = extract_features(reference, np.load("query.npy"))
scores = detector.decision_function(features)
labels = detector.predict(features)  # 1 for a positive score (stego), 0 otherwise
```
