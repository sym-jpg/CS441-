"""Last-block CLIP fine-tuning. Import/help/preflight never load CLIP weights."""
import argparse
import json
import math
import random
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .__main__ import PROJECT, image_paths, load_data, verify_images
from .audit import THRESHOLD, training_weights, dataset_audit, validation_audit
from .images import (BACKBONE, IMAGE_CONFIG, JPEG_HISTORY, TRAIN_VIEWS,
                     VALIDATION_VIEWS, image_views)
from artwork_classifier_refactor.artwork_classifier.data.io import sha256, write_json, write_csv

CHECKPOINT_VERSION = 1


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if name == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable; install a CUDA-enabled PyTorch build or use --device cpu')
    return torch.device(name)


class ClipClassifier(nn.Module):
    """Use CLIP's original forward; gradients flow through frozen ln_post/proj."""
    def __init__(self, visual, mode='last-block'):
        super().__init__()
        if mode not in ('last-block', 'frozen'):
            raise ValueError('Unknown training mode')
        self.visual = visual.float().requires_grad_(False)
        self.mode = mode
        if mode == 'last-block':
            self.visual.transformer.resblocks[-1].requires_grad_(True)
        self.head = nn.Linear(visual.output_dim, 1)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.visual.eval()
        if self.mode == 'last-block':
            self.visual.transformer.resblocks[-1].train(mode)
        return self

    def forward(self, pixels):
        # Do NOT wrap the visual forward in no_grad: last block needs gradients.
        features = F.normalize(self.visual(pixels).float(), dim=-1)
        return self.head(features).squeeze(-1)

    def parameter_report(self):
        return {
            'total_parameters': sum(p.numel() for p in self.parameters()),
            'trainable_parameters': sum(p.numel() for p in self.parameters() if p.requires_grad),
            'trainable_names': [n for n, p in self.named_parameters() if p.requires_grad],
        }


def load_backbone(cache_dir):
    import clip
    # clip.load checks the named checkpoint hash. CPU load keeps FP32 parameters.
    base, transform = clip.load(BACKBONE, device='cpu', jit=False, download_root=str(cache_dir))
    return base.visual.float(), transform


class ViewDataset(Dataset):
    def __init__(self, paths, rows, weights, transform, views):
        self.paths, self.rows, self.weights = paths, rows, weights
        self.transform, self.views = transform, tuple(views)

    def __len__(self):
        return len(self.rows) * len(self.views)

    def __getitem__(self, index):
        row_index, view_index = divmod(index, len(self.views))
        view = self.views[view_index]
        pixels = self.transform(image_views(self.paths[row_index], (view,))[view])
        return pixels, float(self.rows[row_index]['label']), float(self.weights[row_index])


def make_optimizer(model, block_lr, head_lr, weight_decay):
    groups = [{'params': list(model.head.parameters()), 'lr': head_lr}]
    if model.mode == 'last-block':
        groups.append({'params': list(model.visual.transformer.resblocks[-1].parameters()),
                       'lr': block_lr})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def train_epoch(model, loader, optimizer, device):
    model.train()
    loss_sum, count = 0.0, 0
    for pixels, labels, weights in loader:
        pixels = pixels.to(device)
        labels = labels.to(device=device, dtype=torch.float32)
        weights = weights.to(device=device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        losses = F.binary_cross_entropy_with_logits(model(pixels), labels, reduction='none')
        # Mean-one image weights; equal repeats give each view 1 / n_views of
        # the normalized empirical objective. Do not normalize each batch by its
        # weight sum (that changes the intended objective, especially at batch=1).
        loss = (losses * weights).mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite training loss')
        loss.backward()
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0,
                                error_if_nonfinite=True)
        optimizer.step()
        loss_sum += loss.item() * len(labels)
        count += len(labels)
    return loss_sum / count


@torch.no_grad()
def score_views(model, transform, paths, rows, device, batch_size, workers, views=VALIDATION_VIEWS):
    model.eval()
    scores = {}
    for view in views:
        data = ViewDataset(paths, rows, np.ones(len(rows)), transform, (view,))
        loader = DataLoader(data, batch_size=batch_size, shuffle=False, num_workers=workers)
        chunks = [torch.sigmoid(model(pixels.to(device))).cpu().numpy()
                  for pixels, _, _ in loader]
        scores[view] = np.concatenate(chunks)
    return scores


def checkpoint_payload(model, config, epoch):
    return {
        'version': CHECKPOINT_VERSION, 'mode': model.mode, 'image_config': IMAGE_CONFIG,
        'jpeg_history': JPEG_HISTORY, 'threshold': THRESHOLD, 'epoch': epoch,
        'config': config,
        'head': {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()},
        'last_block': ({k: v.detach().cpu().clone()
                        for k, v in model.visual.transformer.resblocks[-1].state_dict().items()}
                       if model.mode == 'last-block' else None),
    }


def restore_checkpoint(model, payload):
    if (payload.get('version') != CHECKPOINT_VERSION or payload.get('image_config') != IMAGE_CONFIG
            or payload.get('jpeg_history') != JPEG_HISTORY or payload.get('mode') != model.mode
            or payload.get('threshold') != THRESHOLD):
        raise ValueError('Checkpoint mode/version/preprocessing mismatch')
    model.head.load_state_dict(payload['head'], strict=True)
    if model.mode == 'last-block':
        model.visual.transformer.resblocks[-1].load_state_dict(payload['last_block'], strict=True)


def atomic_checkpoint(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def prepare_data(args):
    train, validation, annotations = load_data(args)
    train_paths = image_paths(args.root, train)
    val_paths = image_paths(args.root, validation)
    verify_images(train, train_paths)
    verify_images(validation, val_paths)
    weights, balance = training_weights(train, annotations)
    report = {'dataset': dataset_audit(train, validation, annotations), 'training_balance': balance}
    return train, validation, annotations, train_paths, val_paths, weights, report


def run_training(args):
    # Refuse overwrites before loading data, downloading weights or running any fit.
    if args.output.exists():
        raise FileExistsError(f'Output already exists: {args.output}')
    device = resolve_device(args.device)
    train, validation, annotations, paths, val_paths, weights, report = prepare_data(args)
    seed_everything(args.seed)
    visual, transform = load_backbone(args.cache_dir)
    model = ClipClassifier(visual, args.mode).to(device)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(manifest_sha256=sha256(args.manifest), split_sha256=sha256(args.split),
                  content_labels_sha256=sha256(args.content_labels) if args.content_labels else None,
                  training_views=list(TRAIN_VIEWS), threshold=THRESHOLD,
                  checkpoint_selection='fixed final epoch; no validation-based selection',
                  precision='float32', device_used=str(device),
                  gpu_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                  versions={p: version(p) for p in ('torch', 'torchvision', 'numpy', 'Pillow', 'scikit-learn', 'clip')})
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'config.json', config)
    write_json(args.output / 'parameters.json', model.parameter_report())
    write_json(args.output / 'status.json', {'state': 'running'})
    generator = torch.Generator().manual_seed(args.seed)
    dataset = ViewDataset(paths, train, weights, transform, TRAIN_VIEWS)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, generator=generator,
                        num_workers=args.workers, pin_memory=device.type == 'cuda')
    optimizer = make_optimizer(model, args.block_lr, args.head_lr, args.weight_decay)
    history = []
    started = time.perf_counter()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    try:
        for epoch in range(1, args.epochs + 1):
            epoch_start = time.perf_counter()
            loss = train_epoch(model, loader, optimizer, device)
            history.append({'epoch': epoch, 'train_weighted_bce': loss,
                            'seconds': time.perf_counter() - epoch_start})
            write_json(args.output / 'history.json', history)
            atomic_checkpoint(args.output / 'last.pt', checkpoint_payload(model, config, epoch))
            print(json.dumps(history[-1]), flush=True)
        # No validation images are encoded until all fixed training epochs finish.
        scores = score_views(model, transform, val_paths, validation, device, args.batch_size, args.workers)
        report.update(validation=validation_audit(validation, scores, annotations), run=config,
                      runtime={'total_seconds': time.perf_counter() - started,
                               'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device)
                               if device.type == 'cuda' else None})
        records = []
        for i, row in enumerate(validation):
            record = {k: row[k] for k in ('sample_id', 'source_id', 'category', 'label', 'format')}
            for view, values in scores.items():
                record[f'{view}_ai_score'] = float(values[i])
                record[f'{view}_prediction'] = int(values[i] >= THRESHOLD)
            records.append(record)
        write_csv(args.output / 'predictions.csv', records, list(records[0]))
        write_json(args.output / 'metrics.json', report)
        write_json(args.output / 'status.json', {'state': 'complete', 'epochs': args.epochs})
        print(json.dumps(report['validation']['canonical'], indent=2))
    except BaseException as exc:
        write_json(args.output / 'status.json', {'state': 'failed', 'error': str(exc)})
        raise


def predict(args):
    payload = torch.load(args.model, map_location='cpu', weights_only=True)
    device = resolve_device(args.device)
    visual, transform = load_backbone(args.cache_dir)
    model = ClipClassifier(visual, payload['mode']).to(device)
    restore_checkpoint(model, payload)
    scores = score_views(model, transform, [args.image], [{'label': 0}], device, 1, 0, ('canonical',))
    score = float(scores['canonical'][0])
    print(json.dumps({'label': int(score >= THRESHOLD),
                      'class': 'ai' if score >= THRESHOLD else 'human', 'ai_score': score}, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description='Fine-tune only the last CLIP visual block and a linear head')
    commands = parser.add_subparsers(dest='command', required=True)
    preflight = commands.add_parser('preflight', help='check metadata and image hashes; no CLIP load or training')
    train = commands.add_parser('train', help='explicitly start real training')
    inference = commands.add_parser('predict', help='predict with last.pt plus the original CLIP checkpoint')
    for command in (preflight, train):
        command.add_argument('--root', type=Path, default=PROJECT)
        command.add_argument('--manifest', type=Path, default=PROJECT / 'data/manifests/dataset.csv')
        command.add_argument('--split', type=Path, default=PROJECT / 'data/splits/official_seed42.csv')
        command.add_argument('--content-labels', type=Path)
    for command in (preflight, train, inference):
        command.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    for command in (train, inference):
        command.add_argument('--cache-dir', type=Path, default=PROJECT / 'data/cache/clip')
    train.add_argument('--mode', choices=('last-block', 'frozen'), default='last-block')
    train.add_argument('--epochs', type=int, default=5)
    train.add_argument('--batch-size', type=int, default=8)
    train.add_argument('--block-lr', type=float, default=1e-5)
    train.add_argument('--head-lr', type=float, default=1e-3)
    train.add_argument('--weight-decay', type=float, default=1e-2)
    train.add_argument('--seed', type=int, default=42)
    train.add_argument('--workers', type=int, default=0, help='0 is portable to Windows')
    train.add_argument('--output', type=Path, default=PROJECT / 'outputs/clip_last_block')
    inference.add_argument('--model', type=Path, required=True)
    inference.add_argument('--image', type=Path, required=True)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == 'train':
            if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or not 0 <= args.seed < 2**32:
                raise ValueError('epochs/batch-size must be positive, workers nonnegative, seed in [0, 2**32)')
            if any(not math.isfinite(v) or v <= 0 for v in (args.block_lr, args.head_lr)):
                raise ValueError('Learning rates must be finite and positive')
            if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
                raise ValueError('weight-decay must be finite and nonnegative')
            run_training(args)
        elif args.command == 'preflight':
            device = resolve_device(args.device)
            *_, report = prepare_data(args)
            report.update(device=str(device), clip_weights_loaded=False, training_started=False)
            print(json.dumps(report, indent=2))
        else:
            if not args.image.is_file():
                raise FileNotFoundError(args.image)
            predict(args)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
