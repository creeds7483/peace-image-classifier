# Peace — Image Classification and Live Webcam

This project prepares the Week 2 image-classification model and the
Week 3 live-camera demonstration. The confirmed Team 7 topic is
**Apple / Banana / Orange**. Keep these three class names when preparing the
dataset and recording your demonstration.

GitHub username: `creeds7483`. Intended repository destination:
`https://github.com/creeds7483/peace-image-classifier`. Account verification,
repository creation, and publication have not yet been confirmed. The
project-local Git email remains `creedskart@gmail.com`.

The included public dataset contains **60 images per class**. The locally
trained model used **144 training images** and correctly classified **36 of 36
held-out test images (100%)** in the workshop split. See `artifacts/metrics.json`
and [DATASET_SOURCE.md](DATASET_SOURCE.md) for the measured results, source and
CC BY-SA 4.0 attribution. The separate `external_test/` images are reserved for
an additional evaluation and are never used to fit the model. The separate source
Test subset also scored **45/45 (100%)**; see `artifacts/external_test_metrics.json`.
These scores measure standardized public images, not webcam reliability.

`dataset.zip` is ready to upload. `Week2_Executed_Locally.ipynb` records a verified
local run of the standalone training cells with only Colab file UI simulated.
It is labelled local execution and does not claim a Google Colab or Drive run.
Google account setup, a saved Colab run, and the physical webcam check remain pending.

## Start in Colab

1. Add real, labelled images to one folder per class. Start with at least
   20 varied images per class. See `dataset/README.md` for the folder layout.
2. ZIP the dataset folder. Upload `Week2_Image_Classification.ipynb` to
   [Google Colab](https://colab.research.google.com/) and run its cells in order.
3. Upload your dataset ZIP when prompted. Run training, view the measured
   accuracy and confusion matrix, then download the model bundle.
4. Unzip that bundle. Open `Week3_Live_Webcam.ipynb` in Colab and upload
   `model_classifier.pkl` plus `metadata.json`.
5. Run the camera cell, click **Start camera**, allow browser camera access,
   and show one clear, centred object. Click **Stop** to release the camera.
6. Save the notebooks with your executed outputs in your own Drive, and submit
   the saved notebook links plus the required model/report files.

Both notebooks include their code and run independently after upload. The saved
notebook templates contain no precomputed scores. Training writes measured
results to `artifacts/metrics.json`; use those results when reporting accuracy.
Save executed notebook outputs in your own Colab account.

The included `artifacts/model_classifier.pkl` and `artifacts/metadata.json` can
be uploaded directly to Week 3. Run Week 2 yourself to reproduce the training
and save the executed notebook outputs for your submission.

## Run on your computer

Open a terminal in this project folder. Python 3.12 is a suitable choice.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py --dataset dataset --output artifacts
.\.venv\Scripts\python.exe predict.py --model artifacts/model_classifier.pkl --metadata artifacts/metadata.json --image path/to/photo.jpg
```

If you already have a Python environment containing the requirements, use its
Python command directly. The local command predicts one image; the live webcam
demonstration is in the Week 3 Colab notebook.

## How the model works

OpenCV reads each image in **BGR** colour order. The code resizes it to
**64 × 64**, flattens the three colour channels into **12,288** values, converts
them to **float32**, and divides by **255**. A linear support vector machine
(`sklearn.svm.SVC(kernel="linear")`) learns from the training images.

The data split is **80% training / 20% testing**, stratified by class with seed
**42**. Each class needs enough different images for both groups. Same-class
images with identical preprocessed features are removed before splitting.
An identical image with different labels or an unreadable supported image file
stops training so you can fix the dataset.

Week 3 applies the **same BGR, 64 × 64, float32/255 preprocessing** to each
browser-camera frame. It checks the model's feature count and metadata before
prediction. Remote Colab receives frames from your browser; it does not use
`cv2.VideoCapture(0)` to access your computer's camera.

This is a **whole-image classifier**. It labels the entire frame and always
chooses a learned class; it does not locate objects, count several objects,
or recognise unknown classes. Use one object at a time with training-like
backgrounds. A random image split can score better than an unfamiliar live
camera scene, especially when many photos come from the same session.

## Training outputs

| File | Purpose |
| --- | --- |
| `model_classifier.pkl` | Plain pickle containing the fitted sklearn SVC |
| `metadata.json` | Class names, exact preprocessing, library versions and model hash |
| `metrics.json` | Measured held-out accuracy and per-class evaluation |
| `confusion_matrix.png` | Saved evaluation chart |
| `confusion_matrix.csv` | Actual-versus-predicted image counts |
| `split_manifest.json` | Training/test files and hashes, plus excluded duplicates |
| `train_manifest.csv`, `test_manifest.csv` | The same split records in table form |

Keep the model and metadata together. Pickle can run code when loaded; upload
only your own exported model or a file you trust. The webcam notebook rejects
an incompatible preprocessing contract or sklearn version. Recreate the model
using a matching environment if necessary.

The code uses plain `pickle.dump` because the supplied Week 3 notebook uses
`pickle.load`. A joblib dump should be loaded through joblib and is not assumed
to be compatible with that plain-pickle workflow.

## Verify the project code

```powershell
python -m unittest -v test_train.py
```

The tests create temporary generated images **only as test fixtures** to check
preprocessing, duplicate handling, split reproducibility, safe ZIP extraction
and model export. They do not supply a project dataset or reported project
accuracy. Temporary fixture results are deleted after each test.

## References

- [Machine Learning Workshop](https://github.com/sathwikshetty0/Machine-Learning-Workshop)
- [Supplied Week 3 notebook](https://colab.research.google.com/drive/19ArqvzJGDTBwiFlys0Q5yAOvkNkwI9I4)

The supplied live-camera notebook's illustrative grayscale 8 × 8 preprocessing
is replaced with the exact colour 64 × 64 pipeline used for training here.
