# Custom augmentations

`train(augmentations=[...])` adds your own augmentations to training. It takes
a list of callables. Each one gets a training image and returns it changed.
It is off by default.

```python
import cv2
from libreyolo import LibreYOLO
from libreyolo.data.augment import Blur, MedianBlur


def gaussian_blur(image):
    # image: RGB uint8 numpy array (H, W, 3). Return the same shape.
    return cv2.GaussianBlur(image, (5, 5), 0)


model = LibreYOLO("LibreYOLO9t.pt")
model.train(
    data="coco8.yaml",
    augmentations=[Blur(blur_limit=(3, 7), p=0.1), gaussian_blur],
)
```

## Ready-made entries

| Entry | What it does |
|---|---|
| `Blur(blur_limit=(3, 7), p=0.5)` | Box (mean) blur with a random odd kernel size in `blur_limit`, applied with probability `p`. |
| `MedianBlur(blur_limit=(3, 7), p=0.5)` | Median blur, same parameters. |

Both use OpenCV only and take the same parameters as `A.Blur` and
`A.MedianBlur` from Albumentations.

## Albumentations

Albumentations pixel transforms (`ImageOnlyTransform`: `A.Blur`,
`A.GaussNoise`, `A.CLAHE`, `A.RandomBrightnessContrast`, ...) work as entries,
including inside `A.Compose` or `A.OneOf`. LibreYOLO does not install
Albumentations; install it yourself if you want it.

## How it runs

- The entries run in order on every training image as it is loaded, before
  the model's own augmentations (mosaic, mixup, affine, HSV, flips). In a
  mosaic, each of the source images is augmented on its own.
- They see RGB. Validation images are never augmented.
- With `cache="ram"` or `cache="disk"` the clean image is cached and the
  entries run again on every load, so random augmentations change every epoch.
- The run's `train_config.yaml` and checkpoints record the entries as text
  (their `repr`), not the objects.

## Limitations

- **Pixel changes only.** Boxes, masks, keypoints and angles are not passed to
  the entries and are not updated. Blur, noise, colour and contrast are fine.
  Crops, flips, rotations and resizes would leave the labels in the wrong
  place. A result with a different shape is refused with an error, and
  Albumentations transforms that move pixels are refused up front. A
  same-shape geometric change in your own function (a flip) cannot be
  detected, so do not write one; use the built-in options (`degrees`,
  `translate`, `mosaic_scale`, `shear`, `perspective`, `flip_prob`, `flipud`).
- **Python API only.** The CLI cannot take a Python function.
- **Picklable entries with `workers > 0` on macOS and Windows.** The loader
  processes receive a copy of the entries. Use a module-level function or a
  class instance, not a lambda or a function defined inside another function.
- **Not restored on resume.** Pass `augmentations=` again when resuming with
  `train(resume=...)`.
- **Supported model families.** Families whose training data goes through the
  shared detection, segmentation, OBB or pose datasets (YOLOX, YOLOv9,
  YOLO-NAS, D-FINE, DEIM, RT-DETR, RF-DETR and others). Other families, such
  as classification and semantic segmentation, raise an error saying the option
  is not supported for them yet. Event-histogram inputs are refused too: the
  entries take 8-bit images, not count channels.
