# Card and Field Detection

Trains a local detector that finds a Malaysian ID or driving license and its fields. All steps run on this machine; the only download is TorchVision's COCO-pretrained starting weights.

Run every command from the repository root.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements-detection.txt
```

The first `pip` line is for an NVIDIA GPU. Skip it to train on the CPU, which is much slower.

## Train on synthetic data

```powershell
python -m detection.generate_synthetic --count 1500
python -m detection.prepare
python -m detection.browse
python -m detection.train --epochs 10
python -m detection.evaluate
```

`browse` writes `browse.html` next to the dataset. Open it to check boxes and filter by split or label; it loads nothing from the internet.

The commands write `training/data/synthetic/` and `models/detector.pt`, both ignored by Git. Restart the API to load the model.

**Synthetic scores do not predict accuracy on real cards.** The generated layouts are simplified, contain no real artwork, and are marked `SYNTHETIC`. Use this model to exercise the pipeline and to pre-train, not in production.

## Labels

Draw boxes around the printed value only, not its caption. Use one box per label per card.

| Label | Draw the box around |
|---|---|
| `mykad` | The whole MyKad |
| `driving_license` | The whole driving license |
| `portrait` | The main photo, not the ghost image |
| `id_number` | The 12-digit number |
| `name` | All lines of the holder's name |
| `address` | All address lines, including postcode and state |
| `license_class` | The class codes, such as `B2 D` |
| `validity` | Both dates together |
| `chip` | The contact chip on a MyKad |
| `flag` | The printed Malaysian flag |
| `card_title` | The printed heading, such as `KAD PENGENALAN MALAYSIA` |
| `logo` | The main printed logo, such as MyKad or JPJ |
| `ghost_portrait` | The small, faded copy of the photo |
| `citizenship` | `WARGANEGARA` on a MyKad, or the nationality value on a license |
| `religion` | `ISLAM`, when printed |
| `gender` | `LELAKI` or `PEREMPUAN` |

These boxes only locate parts of a card. They are not evidence that a card is genuine.

Leave out a field that is unreadable or cut off. Include some images with no card and no boxes, so the detector learns to stay silent.

## Add real images

Only use images you have permission to use for training. Blacking out a field also removes what the detector needs to learn, so treat the whole dataset as sensitive personal data: keep it on an encrypted disk, restrict access, and set a deletion date.

1. Run [CVAT Community Edition](https://docs.cvat.ai/docs/administration/basics/installation/) (MIT) locally with Docker. Do not upload identity images to the hosted cvat.ai service.
2. Name files `<document>__<shot>.jpg`, for example `doc014__02.jpg`. Images sharing a `<document>` stay in one split, which stops the same card appearing in both training and test data. Do not put names or ID numbers in file names.
3. Create a CVAT project with exactly the labels above, and annotate with rectangles.
4. Export as **COCO 1.0** and arrange the files like this:

   ```text
   training/data/real/
   ├── annotations.json    # CVAT's instances_default.json, renamed
   └── images/
   ```

5. Validate, fine-tune from the synthetic model, and evaluate on real test images:

   ```powershell
   python -m detection.prepare --data training/data/real
   python -m detection.train --data training/data/real --init models/detector.pt --output models/detector-real.pt
   python -m detection.evaluate --data training/data/real --model models/detector-real.pt
   ```

`prepare` stops on missing or unreadable files, unknown labels, invalid boxes, EXIF-rotation mismatches, and identical images in different groups. It does not find near-duplicates.

## Licenses

- TorchVision code: BSD-3-Clause. pycocotools: BSD-2-Clause. EasyOCR: Apache-2.0.
- TorchVision does not state a separate license for its COCO-pretrained weights, which were trained on images with their own terms. Review this before commercial release.
- No Roboflow data, annotations, or weights are used. A dataset's CC BY license does not show that the people pictured agreed to their ID being used, so check consent as well before importing any public ID dataset.
