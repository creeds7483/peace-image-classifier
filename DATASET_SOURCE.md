# Dataset source and attribution

Mihai Oltean, **Fruits-360 dataset**, 2017 onwards.

- Source: https://github.com/fruits-360/fruits-360-100x100
- Source snapshot: `bed1c24ee70de1569272de3882fbde88211c08b5`
- License: [Creative Commons Attribution-ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- Creator: https://mihaioltean.github.io
- Changes: selected a small subset, renamed files, and grouped apple, banana, and orange varieties into three class folders. Original JPEG pixels are unchanged. The subset is distributed under CC BY-SA 4.0.
- `dataset/`: 60 images per class (180 total), selected from the source Training folder for the workshop's stratified 80/20 split.
- `external_test/`: 15 images per class (45 total), selected only from the source Test folder for an additional check. It is never used to fit the model.
- `dataset_provenance.csv` records every source URL, source class, source split, snapshot, and file SHA-256.

These are public dataset images, not photographs collected by the student. Images show centered fruit on standardized white backgrounds. Nearby source frames can look similar; random-split accuracy is likely optimistic for real webcam use. Test with fresh photographs and varied lighting before claiming webcam reliability.
