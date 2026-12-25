import os
import json
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from config import (
    IMG_DIR,
    LABEL_DIR,
    classification_label_offset,
    image_h,
    image_w,
)

# Data argumentation and normalization for training
# Just normalization for validation
data_transforms = {
    'train' : transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.125, contrast=0.125, saturation=0.125),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.562, 0.433, 0.386], std=[0.325, 0.280, 0.258])
    ]),
    'val' : transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.562, 0.433, 0.386], std=[0.325, 0.280, 0.258])
    ]),
}

class FaceRecognitionDataset(Dataset):
    def __init__(self, images_dir=IMG_DIR, labels_dir=LABEL_DIR, transform=None):
        images_dir = Path(images_dir)
        labels_dir = Path(labels_dir)
        image_paths = sorted(images_dir.glob('*.jpg'))
        if not image_paths:
            raise FileNotFoundError(f"No JPG images found in {images_dir}")

        records = []
        identity_ids = set()
        for image_path in image_paths:
            label_path = labels_dir / f"{image_path.stem}.json"
            if not label_path.is_file():
                raise FileNotFoundError(f"Label not found for image: {image_path}")

            with label_path.open('r', encoding='utf-8') as label_file:
                label = json.load(label_file)
            person_id = label['id']
            attack_type = label['attack']
            records.append((image_path, person_id, attack_type))
            identity_ids.add(person_id)

        self.unique_ids = sorted(identity_ids)
        id2idx = {person_id: index for index, person_id in enumerate(self.unique_ids)}
        attack2idx = {
            'real': 0,
            'attack1': 1,
            'attack2': 2,
            'attack3': 3,
            'attack4': 4,
        }
        self.samples = [
            (image_path, id2idx[person_id], attack2idx[attack_type])
            for image_path, person_id, attack_type in records
        ]
        self.transformer = transform or data_transforms['train']

    def __len__(self): # 데이터셋 길이
        return len(self.samples)

    def __getitem__(self, i): # 특정 1개 샘플 get
        image_path, id_idx, attack_idx = self.samples[i]
        with Image.open(image_path) as image_file:
            image = image_file.convert('RGB').resize(
                (image_w, image_h), Image.BILINEAR
            )

        if self.transformer:
            image = self.transformer(image)

        label = torch.tensor(
            [id_idx, attack_idx + classification_label_offset], dtype=torch.long
        )

        return image, label