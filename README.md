# Semantic Segmentation of Underwater Imagery

Pixel-wise segmentation of underwater scenes into 8 classes on the [SUIM dataset](https://arxiv.org/abs/2004.01241), built with PyTorch Lightning. The project compares a U-Net and a SUIM-Net, both implemented from scratch, with a U-Net using an ImageNet-pretrained ResNet-50 encoder. It also includes a Streamlit demo.

Developed by Kevin Del Gaudio for the course *Advanced Computational Techniques for Big Imaging and Signal Data*. The [presentation slides](SUIM_project_presentation.pdf) summarise the whole project.

![Prediction on a test image](docs/images/prediction_reef.png)

## Results

Mean ± standard deviation over 3 seeds (42, 43, 44). The final model was selected on validation mIoU; the other configurations were evaluated on the 110 test images for comparison only.

| Configuration | Loss | Augmentation | val mIoU | test mIoU |
|---|---|:---:|---|---|
| U-Net | CE | no | 0.416 ± 0.009 | 0.477 ± 0.014 |
| U-Net | CE | yes | 0.464 ± 0.015 | 0.521 ± 0.015 |
| U-Net | CE + Generalized Dice | yes | 0.455 ± 0.019 | 0.503 ± 0.000 |
| SUIM-Net | CE | yes | 0.416 ± 0.018 | 0.490 ± 0.033 |
| **U-Net, pretrained ResNet-50 encoder** | CE | yes | **0.577 ± 0.004** | **0.667 ± 0.016** |

Per-class test IoU of the final model:

| Code | Class | Mask colour | Test IoU |
|---|---|---|---|
| BW | Background (water body) | black | 0.885 ± 0.007 |
| HD | Human divers | blue | 0.782 ± 0.013 |
| PF | Aquatic plants and sea-grass | green | 0.220 ± 0.079 |
| WR | Wrecks and ruins | cyan | 0.691 ± 0.020 |
| RO | Robots (AUVs/ROVs/instruments) | red | 0.697 ± 0.046 |
| RI | Reefs and invertebrates | magenta | 0.659 ± 0.020 |
| FV | Fish and vertebrates | yellow | 0.761 ± 0.004 |
| SR | Sea-floor and rocks | white | 0.646 ± 0.026 |

- **Transfer learning** gives the largest gain of all the changes tested.
- **Data augmentation** narrows the train/validation gap and improves generalisation.
- **CE + Generalized Dice** does not improve on plain cross-entropy.
- **Aquatic plants** are the weakest class: 61% of their pixels are predicted as reefs, one of the two most frequent classes.

These scores are not directly comparable with the benchmark in the SUIM paper, which merges some of the 8 classes.

<details>
<summary>Confusion matrix and a failure case</summary>

Row-normalised confusion matrix of the final model (seed 42):

<img src="docs/images/confusion_matrix.png" alt="Confusion matrix" width="560">

Sea-grass (green) predicted as reef (magenta):

![Failure case](docs/images/failure_plants.png)

</details>

## Method

- **Data:** 1525 train/validation images, split 85/15 with a fixed seed, and 110 test images.
- **Input:** 320×240 (320×256 for the ResNet-50 encoder), normalised with ImageNet statistics.
- **Augmentation:** horizontal flip, affine transforms, brightness/contrast, blur or noise, and a custom red-channel attenuation that simulates light absorption at different depths.
- **Training:** AdamW with cosine annealing, learning rate 1e-3 from scratch and 1e-4 for fine-tuning, batch size 16, up to 300 epochs with early stopping.
- **Checkpointing:** the epoch with the highest validation mIoU is kept.

## Repository structure

```
├── notebooks/
│   ├── 1_data_exploration.ipynb   # class statistics, class weights, augmentation
│   ├── 2_training.ipynb           # training of the 5 configurations
│   ├── 3_evaluation.ipynb         # test results and error analysis
│   ├── common_vars.ipynb          # shared constants and hyperparameters
│   ├── utils.ipynb                # dataset, transforms, plotting
│   ├── models.ipynb               # U-Net, SUIM-Net, losses, Lightning module
│   ├── csv_logs/, tb_logs/        # training logs (CSV and TensorBoard)
│   ├── test_results/              # test metrics and confusion matrices
│   └── graphs/                    # architecture graphs
├── demo/                          # Streamlit app
├── docs/images/                   # figures used in this README
└── SUIM_project_presentation.pdf
```

The dataset and the checkpoints are not included. The notebooks download the dataset from Kaggle (176 MB), and the checkpoints are on [Google Drive](https://drive.google.com/drive/folders/1s1YM4uC_9nXwhU9PR6_RcZZDXxY0dwxW?usp=drive_link).

## Running the notebooks

The notebooks are designed for Google Colab with a GPU.

1. Upload the `notebooks` folder to your Google Drive.
2. In the first code cell of each numbered notebook, set `PATH` to that folder.
3. Create a Kaggle API token from your Kaggle account settings and paste it in the second code cell, in place of `your_token`. Do not commit it.
4. Open the [checkpoints folder](https://drive.google.com/drive/folders/1s1YM4uC_9nXwhU9PR6_RcZZDXxY0dwxW?usp=drive_link) and add a shortcut to it inside your `notebooks` folder.
5. Run the notebooks.

The training cells of `2_training.ipynb` can take up to 9 hours. You can skip them: the plots and tables are built from the saved logs. `3_evaluation.ipynb` uses the provided checkpoints and does not need the training notebook to be run first.

## Running the demo

Requires Python 3.12. From the repository root:

```bash
cd demo
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows (PowerShell):

```powershell
cd demo
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.venv\Scripts\Activate.ps1
```

Then install the dependencies (the CPU build of PyTorch is enough):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Create a `demo/checkpoints` folder, download `final_checkpoint/unet_resnet50_finetuned.ckpt` (373 MB) from [Google Drive](https://drive.google.com/drive/folders/1s1YM4uC_9nXwhU9PR6_RcZZDXxY0dwxW?usp=drive_link) and place it there. Keep only one file in that folder. Then, from `demo`:

```bash
streamlit run streamlit_app.py
```

The app opens at http://localhost:8501. Upload an image or pick a sample to see the predicted mask, the overlay, a confidence map and the share of each class.

## References

- M. J. Islam et al., [*Semantic Segmentation of Underwater Imagery: Dataset and Benchmark*](https://arxiv.org/abs/2004.01241), IROS 2020.
- O. Ronneberger, P. Fischer, T. Brox, [*U-Net: Convolutional Networks for Biomedical Image Segmentation*](https://arxiv.org/abs/1505.04597), MICCAI 2015.
- C. H. Sudre et al., [*Generalised Dice overlap as a deep learning loss function for highly unbalanced segmentations*](https://arxiv.org/abs/1707.03237), DLMIA 2017.

## License

The code is released under the [MIT License](LICENSE). The SUIM images shown in this repository belong to the dataset authors and are not covered by it.
