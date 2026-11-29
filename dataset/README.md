# Add the real dataset here

Create one folder for each confirmed Team 7 class and place its real images
inside it: **Apple / Banana / Orange**.

```text
dataset/
  Apple/
    apple_01.jpg
    apple_02.jpg
  Banana/
    banana_01.jpg
  Orange/
    orange_01.jpg
```

Use at least 20 varied images per class to start; more is better. Use clear,
correctly labelled photos and similar conditions to your webcam demonstration.
Remove copied images and conflicting labels. Never copy the same image into
different class folders. Images with identical 64x64 model features are excluded
from the split, and conflicting labels stop training.

Supported files: JPG, JPEG, PNG, BMP, WEBP, TIF and TIFF. Training stops if a
supported file cannot be decoded. Non-image files are ignored.

These instructions describe the required folder layout. Training must use real
images; the automated code tests use separate temporary fixtures.
