# Unsupervised Domain Adaptation Based on Confidence Filtering for Object Detection

Wei Che Hsu | Cityscapes → FoggyCityscapes | Windows PowerShell

**Training instructions:** [English Word](docs/ConfMix_Training_EN.docx) · [English PDF](docs/ConfMix_Training_EN.pdf) · [中文 Word](docs/ConfMix_Training_ZH.docx) · [中文 PDF](docs/ConfMix_Training_ZH.pdf) · [PowerShell commands as plain text](docs/commands.ps1.txt).

1. Open PowerShell in the repository root, create a Python 3.11 environment, install `requirements.txt` and verify CUDA.
2. Download the clear images, foggy images and fine annotations using an activated [Cityscapes account](https://www.cityscapes-dataset.com/downloads/). The data are not included. If you already have the fully prepared dataset, check its counts instead: 2,975 clear training images, 2,975 foggy training images and 500 foggy validation images.
3. Set the eight-class dataset paths. Verify the bundled checkpoint at `runs/train/city2foggy_source20/weights/last.pt`. Its SHA-256 is `937c76b2377473251951ac82d297273bf856e373d170276f5697a92fe2eaff39`.
4. Start a new 50-epoch adaptation from that checkpoint using the commands in the guide (640 px, batch size 2, SGD, pseudo-label threshold 0.25, fixed mixed-loss weight 1).
5. Evaluate the new run’s `weights/last.pt` at 960 px (main evaluation) and optionally 640 px. Read mAP50 from the `all` row. Save the run directory and the validation output.

The included checkpoint already covers the first 20 epochs on clear images. To repeat that stage separately, follow the optional source20 instructions in the guide; that route also needs the original `yolov5s.pt` and `data/images/bus.jpg`.

Based on [ConfMix](https://github.com/giuliomattolin/ConfMix) ([WACV 2023 paper](https://arxiv.org/abs/2210.11539)) and [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5). See [LICENSE](LICENSE).
