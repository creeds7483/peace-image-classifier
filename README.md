# Peace — Simple Fruit Classifier

This beginner project recognises **Apple, Banana and Orange**.
[GitHub repository](https://github.com/creeds7483/peace-image-classifier)
· GitHub: `creeds7483` · Git email: `creedskart@gmail.com`

## Start in Google Colab

For a simple OpenCV lesson on our assigned topic, open
[Apple / Banana / Orange in Colab](https://colab.research.google.com/github/creeds7483/peace-image-classifier/blob/main/Team7_Fruit_OpenCV.ipynb).
It loads our saved model, shows three real fruit predictions, and includes an optional live camera step.

1. Open [Week 2 training](https://colab.research.google.com/drive/1pDn_JkAcelUcaQTdsvB5bhoutZycgVPV).
2. Choose **Runtime → Run all**. A missing `dataset.zip` downloads automatically from this repository.
3. Download `model.pkl`, `results.txt` and `confusion_matrix.png`. Save your notebook in Drive.
4. Open [Week 3 live webcam](https://colab.research.google.com/drive/1-LT39iW0zRu6Qo5Y_YssGhSwpjjnGXJ9).
   Choose **Runtime → Run all**, then click **Start camera**. A missing `model.pkl` downloads automatically. Click **Stop** when finished.

Downloads use a fixed version of our repository and are checked before use. Existing files stay unchanged.
To use your own dataset or Week 2 model, upload `dataset.zip` or `model.pkl` in Colab's **Files** pane before **Run all**.

The saved simple Week 2 notebook was executed in Colab under `creedskart@gmail.com`: 144 training images, 36 test images, and 36/36 correct predictions (100%).

The `.ipynb` files in this repository also work independently when uploaded to Colab.
They contain the teaching code, so you do not need to import `train.py` there.

## Run on your computer

Open a terminal in this folder, install the libraries, and train:

```powershell
python -m pip install -r requirements.txt
python train.py
```

This reads `dataset.zip` directly and creates the same three result files.
The camera demonstration runs in Colab through your browser.

## How it works

A folder name supplies each image's label. OpenCV turns each colour image into
64 × 64 BGR pixels; the code flattens them into 12,288 numbers and divides by 255.
An SVM learns to separate the three classes. An 80/20 split with seed 42 keeps
the test images out of training. Identical images are removed before splitting.

The supplied ZIP contains **180 real public images: 60 per class**.
The measured run used **144 training images** and predicted **36/36 test images
correctly (100%)**. Read `results.txt` and the confusion matrix for the result.
These are centred fruits on white backgrounds. This score does not measure
webcam accuracy; test varied lighting and backgrounds with your own camera.

The live notebook predicts continuously for up to 60 seconds and releases the
camera when stopped. It labels the whole image and always picks one of the
three fruits. Physical camera testing remains to be done by the student.
**Load only a pickle file you created or trust; pickle loading can run code.**

## Files

- `dataset.zip`: labelled images; no extraction step is needed.
- `train.py`: short local training script.
- `Week2_Image_Classification.ipynb`, `Week3_Live_Webcam.ipynb`: training and live camera lessons.
- `Team7_Fruit_OpenCV.ipynb`: a simple OpenCV lesson for Apple, Banana and Orange.
- `model.pkl`, `results.txt`, `confusion_matrix.png`: measured training outputs.
- `DATASET_SOURCE.md`, `DATASET_LICENSE.txt`: source attribution and CC BY-SA 4.0 terms.

## References

[Original workshop](https://github.com/sathwikshetty0/Machine-Learning-Workshop)
· [Original Week 3 notebook](https://colab.research.google.com/drive/19ArqvzJGDTBwiFlys0Q5yAOvkNkwI9I4)

Both lessons use the same 64 × 64 colour preprocessing and plain pickle model.

[Download all project files](https://github.com/creeds7483/peace-image-classifier/releases/download/v1.0.0/team7-peace-workshop.zip)
