import copy
import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

import config
from arcface_loss import ArcFaceLoss
from data_gen import FaceRecognitionDataset, data_transforms
from vivi import mobilefacenetv3_large


def train_one_epoch(
		model, arcface_loss, data_loader, optimizer, device, epoch, global_step=0
):
	model.train()
	arcface_loss.train()
	total_loss = 0.0
	total_samples = 0

	for batch_index, (images, labels) in enumerate(data_loader, start=1):
		global_step += 1
		images = images.to(device, non_blocking=True)
		labels = labels.to(device, non_blocking=True)
		identity_labels, classification_labels = labels.unbind(dim=1)
		classification_targets = (
			classification_labels - config.classification_label_offset
		)

		optimizer.zero_grad(set_to_none=True)
		classification_logits, embeddings = model(images)
		identity_logits = arcface_loss(embeddings, identity_labels)
		identity_loss = F.cross_entropy(identity_logits, identity_labels)
		classification_loss = F.cross_entropy(
			classification_logits, classification_targets
		)
		loss = (
			config.embedding_weight * identity_loss
			+ config.classification_weight * classification_loss
		)
		loss.backward()
		torch.nn.utils.clip_grad_norm_(
			list(model.parameters()) + list(arcface_loss.parameters()),
			config.grad_clip,
		)
		optimizer.step()

		batch_size = images.size(0)
		total_loss += loss.item() * batch_size
		total_samples += batch_size

		if batch_index % config.print_freq == 0 or batch_index == len(data_loader):
			print(
				f"Epoch [{epoch}/{config.num_epochs}] "
				f"Step [{global_step}] "
				f"Train Loss: {total_loss / total_samples:.4f}"
			)

	return {'train_loss': total_loss / total_samples, 'global_step': global_step}


def evaluate(model, arcface_loss, data_loader, device):
	model.eval()
	arcface_loss.eval()
	total_loss = 0.0
	identity_correct = 0
	classification_correct = 0
	attack_true_positive = 0
	attack_predicted = 0
	total_samples = 0

	with torch.no_grad():
		for images, labels in data_loader:
			images = images.to(device, non_blocking=True)
			labels = labels.to(device, non_blocking=True)
			identity_labels, classification_labels = labels.unbind(dim=1)
			classification_targets = (
				classification_labels - config.classification_label_offset
			)
			classification_logits, embeddings = model(images)
			identity_logits = arcface_loss(embeddings, identity_labels)
			identity_loss = F.cross_entropy(identity_logits, identity_labels)
			classification_loss = F.cross_entropy(
				classification_logits, classification_targets
			)
			loss = (
				config.embedding_weight * identity_loss
				+ config.classification_weight * classification_loss
			)

			batch_size = images.size(0)
			total_loss += loss.item() * batch_size
			total_samples += batch_size
			identity_correct += (identity_logits.argmax(dim=1) == identity_labels).sum().item()
			classification_predictions = classification_logits.argmax(dim=1)
			classification_correct += (
				classification_predictions == classification_targets
			).sum().item()
			attack_true_positive += (
				(classification_predictions > 0) & (classification_targets > 0)
			).sum().item()
			attack_predicted += (classification_predictions > 0).sum().item()

	return {
		'validation_loss': total_loss / total_samples,
		'accuracy': identity_correct / total_samples,
		'classification_accuracy': classification_correct / total_samples,
		'attack_precision': (
			attack_true_positive / attack_predicted if attack_predicted else 0.0
		),
	}


def split_dataset(dataset, validation_split, random_seed):
	if len(dataset) < 2:
		raise ValueError('At least two images are required for train/validation split')
	if not 0.0 < validation_split < 1.0:
		raise ValueError('validation_split must be between 0 and 1')

	validation_size = max(1, int(len(dataset) * validation_split))
	train_size = len(dataset) - validation_size
	if train_size == 0:
		raise ValueError('The train split must contain at least one image')

	generator = torch.Generator().manual_seed(random_seed)
	indices = torch.randperm(len(dataset), generator=generator).tolist()
	train_indices = indices[:train_size]
	validation_indices = indices[train_size:]

	train_dataset = copy.copy(dataset)
	train_dataset.transformer = data_transforms['train']
	validation_dataset = copy.copy(dataset)
	validation_dataset.transformer = data_transforms['val']
	return Subset(train_dataset, train_indices), Subset(validation_dataset, validation_indices)


def save_epoch_metrics(metrics_path, metrics):
	metrics_path = Path(metrics_path)
	metrics_path.parent.mkdir(parents=True, exist_ok=True)
	fieldnames = list(metrics.keys())
	existing_rows = []
	existing_fieldnames = []
	if metrics_path.exists() and metrics_path.stat().st_size > 0:
		with metrics_path.open('r', newline='', encoding='utf-8') as metrics_file:
			reader = csv.DictReader(metrics_file)
			existing_fieldnames = reader.fieldnames or []
			existing_rows = list(reader)
		fieldnames = list(dict.fromkeys(existing_fieldnames + fieldnames))
		if fieldnames != existing_fieldnames:
			with metrics_path.open('w', newline='', encoding='utf-8') as metrics_file:
				writer = csv.DictWriter(metrics_file, fieldnames=fieldnames)
				writer.writeheader()
				writer.writerows(existing_rows)
	write_header = not metrics_path.exists() or metrics_path.stat().st_size == 0
	with metrics_path.open('a', newline='', encoding='utf-8') as metrics_file:
		writer = csv.DictWriter(metrics_file, fieldnames=fieldnames)
		if write_header:
			writer.writeheader()
		writer.writerow(metrics)


def copy_state_dict_to_cpu(module):
	return {
		name: value.detach().cpu().clone()
		for name, value in module.state_dict().items()
	}


def save_checkpoint_atomic(checkpoint, path):
	path = Path(path)
	temporary_path = path.with_suffix(path.suffix + '.tmp')
	torch.save(checkpoint, temporary_path)
	temporary_path.replace(path)


def main():
	device = config.device
	dataset = FaceRecognitionDataset(
		images_dir=config.IMG_DIR,
		labels_dir=config.LABEL_DIR,
		transform=data_transforms['val'],
	)
	train_dataset, validation_dataset = split_dataset(
		dataset, config.validation_split, config.random_seed
	)
	train_loader = DataLoader(
		train_dataset,
		batch_size=config.batch_size,
		shuffle=True,
		num_workers=config.num_workers,
		pin_memory=device.type == 'cuda',
		drop_last=False,
	)
	validation_loader = DataLoader(
		validation_dataset,
		batch_size=config.batch_size,
		shuffle=False,
		num_workers=config.num_workers,
		pin_memory=device.type == 'cuda',
		drop_last=False,
	)
	print(
		f"Images: total={len(dataset)}, train={len(train_dataset)}, "
		f"validation={len(validation_dataset)}"
	)

	num_identity_classes = len(dataset.unique_ids)
	num_classification_classes = config.num_classes - config.classification_label_offset
	model = mobilefacenetv3_large(
		num_classes=num_classification_classes,
		embedding_dim=config.emb_size,
	).to(device)
	arcface_loss = ArcFaceLoss(
		in_features=config.emb_size,
		out_features=num_identity_classes,
	).to(device)
	optimizer = torch.optim.Adam(
		list(model.parameters()) + list(arcface_loss.parameters()),
		lr=config.learning_rate,
		weight_decay=config.weight_decay,
	)

	start_epoch = 1
	global_step = 0
	best_validation_loss = float('inf')
	if config.checkpoint:
		checkpoint = torch.load(config.checkpoint, map_location=device)
		model.load_state_dict(checkpoint['model_state_dict'])
		arcface_loss.load_state_dict(checkpoint['arcface_state_dict'])
		optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
		start_epoch = checkpoint['epoch'] + 1
		global_step = checkpoint.get('global_step', (start_epoch - 1) * len(train_loader))
		best_validation_loss = checkpoint.get(
			'best_validation_loss',
			checkpoint.get('metrics', {}).get('validation_loss', float('inf')),
		)

	checkpoint_dir = Path(config.checkpoint_dir)
	checkpoint_dir.mkdir(parents=True, exist_ok=True)
	metrics_path = checkpoint_dir / 'training_metrics.csv'
	for epoch in range(start_epoch, config.num_epochs + 1):
		epoch_start = time.perf_counter()
		train_metrics = train_one_epoch(
			model, arcface_loss, train_loader, optimizer, device, epoch, global_step
		)
		global_step = train_metrics['global_step']
		validation_metrics = evaluate(
			model, arcface_loss, validation_loader, device
		)
		metrics = {
			'epoch': epoch,
			'step': global_step,
			'train_loss': train_metrics['train_loss'],
			'validation_loss': validation_metrics['validation_loss'],
			'accuracy': validation_metrics['accuracy'],
			'classification_accuracy': validation_metrics['classification_accuracy'],
			'attack_precision': validation_metrics['attack_precision'],
			'total_images': len(dataset),
			'train_images': len(train_dataset),
			'validation_images': len(validation_dataset),
			'elapsed_seconds': time.perf_counter() - epoch_start,
		}
		is_best = metrics['validation_loss'] < best_validation_loss
		if is_best:
			best_validation_loss = metrics['validation_loss']
		print(
			f"Epoch [{epoch}/{config.num_epochs}] Step [{global_step}] "
			f"Train Loss: {metrics['train_loss']:.4f} "
			f"Validation Loss: {metrics['validation_loss']:.4f} "
			f"Accuracy (identity): {metrics['accuracy']:.4%} "
			f"Accuracy (real/attack type): {metrics['classification_accuracy']:.4%} "
			f"Precision (attack): {metrics['attack_precision']:.4%}"
		)
		save_epoch_metrics(metrics_path, metrics)
		checkpoint_snapshot = {
			'format_version': 1,
			'epoch': epoch,
			'global_step': global_step,
			'best_validation_loss': best_validation_loss,
			'metrics': metrics,
			'model_name': 'MobileFaceNetV3',
			'model_config': {
				'variant': 'large',
				'num_classes': num_classification_classes,
				'embedding_dim': config.emb_size,
				'image_size': [config.image_h, config.image_w],
			},
			'arcface_config': {
				'in_features': config.emb_size,
				'out_features': num_identity_classes,
				's': 64.0,
				'm': 0.05,
			},
			'model_state_dict': copy_state_dict_to_cpu(model),
			'arcface_state_dict': copy_state_dict_to_cpu(arcface_loss),
			'optimizer_state_dict': optimizer.state_dict(),
			'identity_ids': dataset.unique_ids,
		}
		last_checkpoint_path = checkpoint_dir / 'last.pt'
		save_checkpoint_atomic(checkpoint_snapshot, last_checkpoint_path)
		print(f"Saved last checkpoint: {last_checkpoint_path}")
		if is_best:
			best_checkpoint_path = checkpoint_dir / 'best.pt'
			save_checkpoint_atomic(checkpoint_snapshot, best_checkpoint_path)
			print(f"Saved best checkpoint (validation loss): {best_checkpoint_path}")


if __name__ == '__main__':
	main()
