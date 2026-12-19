"""Small checks for foreground semantics and leakage-safe evaluation input."""
import numpy as np
import pytest
import torch
from doctamper.training.retrain import VNDataset, counts, metrics


def test_counts_use_strict_threshold_and_correct_foreground():
    prob = torch.tensor([[[.5,.8],[.2,.9]]])
    truth = torch.tensor([[[1.,1.],[0.,0.]]])
    c = counts(prob,truth)[0]
    assert c.tolist() == [1,1,1,1]
    m = metrics(c)
    assert m['f1'] == .5 and m['accuracy'] == .5
    assert m['iou'] == pytest.approx(1/3)


def test_dataset_uses_tampered_and_mask_without_reading_originals(tmp_path):
    import cv2
    import pandas as pd
    # originals deliberately absent: metrics must not leak it into model input.
    image = np.full((512,512,3),200,np.uint8)
    mask = np.zeros((512,512),np.uint8);mask[3:8,7:12] = 255
    cv2.imwrite(str(tmp_path/'tampered.jpg'),image)
    cv2.imwrite(str(tmp_path/'mask.png'),mask)
    rows = pd.DataFrame([dict(tampered_path='tampered.jpg',mask_path='mask.png',
                             original_path='absent.jpg',sample_key='train/Generation/x',tamper_type='Generation')])
    sample = VNDataset(rows,tmp_path,'swin_uper')[0]
    assert sample['image'].shape == (3,512,512)
    assert int(sample['mask'].sum()) == 25
    assert torch.equal(sample['mask'],VNDataset(rows,tmp_path,'swin_uper')[0]['mask'])
