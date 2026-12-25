import os
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # sets device for model and PyTorch tensors

# Model Parameters
image_w = 224
image_h = 224
channel = 3
emb_size = 128

# Training Parameters
num_workers = 2 # for data-loading
grad_clip = 5. # clip gradients at an absolute value of
print_freq = 100 # print training/validation stats every __ batches
checkpoint = None # path of checkpoint, None if none
batch_size = 64
num_epochs = 20 # 약 20 steps
validation_split = 0.2
random_seed = 42
learning_rate = 0.001
weight_decay = 0.0005
classification_weight = 0.5
embedding_weight = 1.0
checkpoint_dir = 'checkpoints'

# Data Parameters
num_classes = 455 # person_idx: 0~449, attack_idx: 450~454
num_samples = 243000
DATA_DIR = 'dataset'
faces_aihub_folder = 'dataset/'
IMG_DIR = 'dataset/images'
LABEL_DIR = 'dataset/labels'
classification_label_offset = 450
pickle_file = 'dataset/faces_aihub_224x224_1.pkl'
pretrained_model_path = 'pretrained_model/mobilefacenet_scripted.pt'