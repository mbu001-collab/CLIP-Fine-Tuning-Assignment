# CLIP Fine-Tuning with Adapters (Flickr8k)

Musab bin Umair, BSAI23018

Assignment 4. CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) fine-tuned with bottleneck adapters on a 1000-pair Flickr8k subset, with a manually implemented symmetric contrastive loss. Assigned method: adapter (even roll number). Full fine-tuning and LoRA were not run.

## Files

```
CLIP-Fine-Tuning-Assignment/
├── README.md
├── CLIP_Full_vs_LoRA_BSAI23018.ipynb
├── reports/
│   └── report_BSAI23018.pdf
├── results/
│   ├── comparison_BSAI23018.csv
│   └── plots/
│       ├── adapter_loss_BSAI23018.png
│       └── retrieval_comparison_BSAI23018.png
└── checkpoints/
    └── link.txt
```

Adapter weights (`clip_adapter.pt`, 7.6 MB): https://drive.google.com/file/d/1kplhcLjqpI41J4i14K6xjp9w7n7VGV3m/view?usp=drive_link

## Setup

- Google Colab, Tesla T4 GPU
- Python packages: `transformers`, `datasets`, `peft`, `accelerate`, `scikit-learn`, `matplotlib`, `pandas`, `pillow`, `tqdm`
- Data: Hugging Face `jxie/flickr8k` (8000 images, 5 captions each), loaded in the notebook

## Run

1. Open the notebook in Colab and select a T4 GPU.
2. Run the cells top to bottom. Seed is 42.
3. Flickr8k is downloaded, one caption per image is selected, and the pairs are split 70/15/15 by image. Training is limited to 1000 pairs.
4. The baseline is measured, adapters are added, and the model is trained for 3 epochs.
5. Results are written to `results/` and the adapter weights to `checkpoints/`.

## Settings

| Setting | Value |
|---|---|
| Adapter bottleneck | 64 (after the MLP in every layer of both encoders) |
| Optimizer | AdamW, lr 1e-4, weight decay 0.01 |
| Batch size / epochs | 16 / 3 |
| Temperature | 0.07 |
| Train / val / test | 1000 / 1200 / 1200 |
| Trainable parameters | 1,982,976 of 153,260,289 (1.29%) |

## Results (1200 held-out test images)

| Metric | Original CLIP | Adapter |
|---|---:|---:|
| Test loss | 1.2023 | 0.2009 |
| Image-to-text R@1 | 52.42 | 57.17 |
| Image-to-text R@5 | 79.50 | 85.00 |
| Text-to-image R@1 | 50.00 | 56.67 |
| Text-to-image R@5 | 79.17 | 82.67 |
| Training time (s) | - | 75.49 |
| Checkpoint size (MB) | - | 7.6 |

Single run with seed 42. See the report for analysis and limitations.
