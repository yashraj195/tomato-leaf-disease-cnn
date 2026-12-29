# Data

Download the tomato leaf disease images (class names match the PlantVillage dataset) and place them like this:

```
data/
├── train/
│   ├── Tomato___Bacterial_spot/            (1,000 images per class)
│   ├── Tomato___Early_blight/
│   ├── ... (10 class folders in total)
│   └── Tomato___healthy/
└── val/                                    (used as the test set)
    ├── Tomato___Bacterial_spot/            (100 images per class)
    ├── ...
    └── Tomato___healthy/
```

Add the link to the original dataset here.
The images are not committed; see `.gitignore`.
