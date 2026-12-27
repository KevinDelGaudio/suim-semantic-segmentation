import numpy as np
import cv2

import torch
import torch.nn as nn

import lightning as L
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchmetrics.classification import MulticlassJaccardIndex, MulticlassConfusionMatrix


# Constants
CLASS_NAMES = ["BW",  # Background (body water)
               "HD",   # Human divers
               "PF",   # Aquatic plants and sea-grass
               "WR",   # Wrecks and ruins
               "RO",   # Robots (AUVs/ROVs/instruments)
               "RI",   # Reefs and invertebrates
               "FV",   # Fish and vertebrates
               "SR"]   # Sea-floor and rocks
NUM_CLASSES   = len(CLASS_NAMES)
IN_CHANNELS   = 3
IMAGENET_MEAN = (0.485, 0.456, 0.406)      # applied to ALL configs
IMAGENET_STD  = (0.229, 0.224, 0.225)      # same as mean


# Hyperparameters
IMG_H, IMG_W = 240, 320        # SUIM-Net input 320x240 (W x H)
LR           = 1e-3            # Baseline LR
FT_LR        = 1e-4            # LR for pretrained arms: reduced LR protects the pretrained encoder
WD           = 1e-4            # Weight Decay for AdamW optimizer


def index_to_rgb(idx):
    """
    Reverses the conversion done by rgb_to_index, for visualisation.
    The input is (H,W) with values in 0-7, the function returns an (H,W,3)
    uint8 mask in RGB order.
    Bit i of the index becomes channel i at full intensity, R being the
    most significant bit, so 0 -> (0,0,0) background/water and
    7 -> (255,255,255) sea-floor/rocks.
    """
    return np.stack([(idx >> 2) & 1, (idx >> 1) & 1, idx & 1], -1).astype(np.uint8) * 255  # (H,W) in 0-7 -> (H,W,3) uint8


def _tail(IMG_H = 240, IMG_W = 320):
    """
    Helper function that returns the smallest list of albumentations that is applied to
    every data split (resize, normalization with IMAGENET mean and std, tensor conversion).
    """
    return [
        A.Resize(height=IMG_H, width=IMG_W, interpolation=cv2.INTER_LINEAR),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),   # image only
        ToTensorV2(),                                        # HWC->CHW, mask stays HW
    ]


def get_eval_transform(IMG_H = 240, IMG_W = 320):
    """
    Converts the list given by _tail() into a albumentation applicable to images and masks
    """
    return A.Compose(_tail(IMG_H, IMG_W))


class LitSegModel(L.LightningModule):
  def __init__(self, model, loss_fun = None, lr = 1e-3, weight_decay=1e-4, max_epochs=60):
    super().__init__()
    self.model = model
    self.loss_fun = loss_fun if loss_fun is not None else nn.CrossEntropyLoss()
    self.lr = lr
    self.weight_decay = weight_decay
    self.max_epochs = max_epochs
    self.save_hyperparameters(ignore=["model", "loss_fun"])

    # Define all metrics to be logged
    self.train_mIoU = MulticlassJaccardIndex(NUM_CLASSES, average="macro")
    self.val_mIoU   = MulticlassJaccardIndex(NUM_CLASSES, average="macro")
    self.val_IoU_pc = MulticlassJaccardIndex(NUM_CLASSES, average="none") # per-class val_IoU
    self.test_mIoU   = MulticlassJaccardIndex(NUM_CLASSES, average="macro")
    self.test_IoU_pc = MulticlassJaccardIndex(NUM_CLASSES, average="none") # per-class test_IoU

    # Multi-Class Confusion Matrix for the test step
    self.test_cm = MulticlassConfusionMatrix(NUM_CLASSES)

  def forward(self, img):
        return self.model(img)

  def configure_optimizers(self):
    optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.max_epochs)
    return {"optimizer": optimizer, "lr_scheduler": scheduler}
