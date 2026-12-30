# OCR Assessment Training Data

Only use consented, anonymized documents. Store identity information outside this repository and remove IC numbers and other personal fields from retained samples.

Create a CSV with these columns:

```csv
image_path,needs_review
samples/correct/001.jpg,0
samples/review/002.jpg,1
```

- `image_path`: Path to a consented, readable image.
- `needs_review`: `0` means the OCR is acceptable; `1` means human review is needed.

Minimum recommended dataset:

- At least 500 labelled images to start
- Both classes represented
- Separate people/documents across training and test sets
- Human verification for the `needs_review` label
- No duplicate or near-duplicate images

The training script automatically extracts free, local features using OpenCV and EasyOCR. It does not upload documents or send data to third-party services.
