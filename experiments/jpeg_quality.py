"""Paired Q90/Q75 aligned SVM experiment. No substitute split is generated."""
import argparse
import csv
import hashlib
import json
import platform
import os
import random
import time
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from artwork_classifier_refactor.artwork_classifier.data.partition import load_partition, require_official_split
from artwork_classifier_refactor.artwork_classifier.evaluation.metrics import evaluate
from artwork_classifier_refactor.artwork_classifier.models.pipeline import FAMILIES as FAMILY_SPECS
from artwork_classifier_refactor_clip_aligned.train import DEFAULT_FAMILIES, collect_views, digest, train_one
from clip_baseline.images import preprocessing_config, preprocessing_key

FAMILIES = ("pixel_baseline", "pixel_rbf", "resnet_rbf")


def require_verified_experimental_split(manifest, split):
    """Explicit alternative policy; never changes or relaxes the official gate."""
    from artwork_classifier_refactor.artwork_classifier.data.io import read_csv
    info = json.loads(split.with_suffix('.json').read_text())
    if info.get('status') != 'verified_experimental' or info.get('provenance_confirmed') is not True:
        raise ValueError('Verified experimental split metadata required')
    if info.get('purpose') != 'independent_controlled_jpeg_quality' or info.get('seed') != 42:
        raise ValueError('Unexpected experimental protocol')
    if info.get('manifest_sha256') != digest(manifest) or info.get('split_sha256') != digest(split):
        raise ValueError('Experimental manifest/split checksum mismatch')
    audit_path = split.parent / info['image_verification_file']
    if audit_path.resolve().parent != split.parent.resolve() or digest(audit_path) != info['image_verification_sha256']:
        raise ValueError('Image verification artifact mismatch')
    rows, assignments, audit = read_csv(manifest), read_csv(split), read_csv(audit_path)
    parts = {r['sample_id']:r['split'] for r in assignments}
    verified = {r['sample_id']:r for r in audit}
    if len(parts)!=len(assignments) or len(verified)!=len(audit) or set(parts)!=set(verified) or set(parts)!={r['sample_id'] for r in rows}:
        raise ValueError('Verification membership mismatch')
    seen = {}
    for row in rows:
        record=verified[row['sample_id']]
        if any(record[k]!=row[k] for k in ('sha256','source_id')) or not record.get('decoded_rgb_sha256'):
            raise ValueError('Image verification identity mismatch')
        for field,value in (('source',row['source_id']),('bytes',row['sha256']),('pixels',record['decoded_rgb_sha256'])):
            if not value or (field,value) in seen and seen[field,value]!=parts[row['sample_id']]:
                raise ValueError(f'Experimental leakage: {field}')
            seen[field,value]=parts[row['sample_id']]
    return info


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)


def feature_identity(rows, family, quality, checkpoint=None):
    """Cache identity includes ordered content, preprocessing, extractor and runtime."""
    from PIL import __version__ as pillow_version
    representation = 'pixels64_lanczos_float32_div255' if family.startswith('pixel') else 'resnet50_imagenet1k_v2'
    config = dict(rows=[[r['sample_id'], r['path'], r['sha256']] for r in rows],
                  preprocessing=preprocessing_config(quality), representation=representation,
                  pillow=pillow_version, numpy=np.__version__, python=platform.python_version())
    if not family.startswith('pixel'):
        import torch
        import torchvision
        config.update(checkpoint_sha256=digest(checkpoint), torch=torch.__version__,
                      torchvision=torchvision.__version__, transform=str(torchvision.models.ResNet50_Weights.IMAGENET1K_V2.transforms()))
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return key, config


def cached_features(rows, root, family, quality, args, partition):
    checkpoint = args.resnet_cache / 'checkpoints/resnet50-11ad3fa6.pth'
    key, config = feature_identity(rows, family, quality, checkpoint)
    config['device_requested'] = args.device
    if not family.startswith('pixel'):
        import torch
        config['cuda_available'] = torch.cuda.is_available()
        config['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    folder = args.cache / preprocessing_key(quality) / partition / key
    array_path, meta_path = folder / 'features.npy', folder / 'features.json'
    if array_path.exists() or meta_path.exists():
        if not (array_path.exists() and meta_path.exists()):
            raise ValueError(f'Incomplete cache, refusing overwrite: {folder}')
        meta = json.loads(meta_path.read_text())
        if meta['identity'] != config or meta['sha256'] != digest(array_path):
            raise ValueError(f'Cache integrity mismatch: {folder}')
        values = np.load(array_path, allow_pickle=False)
        if values.dtype != np.float32 or list(values.shape) != meta['shape']:
            raise ValueError(f'Cache shape/dtype mismatch: {folder}')
        return values
    values, _ = collect_views(rows, root, ('canonical',), family, args.batch_size,
                              args.device, args.resnet_cache, jpeg_quality=quality)
    values = values['canonical'].astype(np.float32, copy=False)
    folder.mkdir(parents=True, exist_ok=False)
    with array_path.open('xb') as stream:
        np.save(stream, values, allow_pickle=False)
    write_json(meta_path, dict(identity=config, shape=list(values.shape), sha256=digest(array_path)))
    return values


def paired_metrics(rows, score90, score75):
    labels = np.array([int(r['label']) for r in rows])
    categories = [r['category'] for r in rows]
    result = {}
    for quality, scores in ((90, score90), (75, score75)):
        metrics = evaluate(labels, scores >= 0, scores, categories)
        metrics['ai_recall'] = metrics['recall']
        metrics['human_recall'] = 1 - metrics['human_fpr']
        result[f'q{quality}'] = metrics
    flips = (score90 >= 0) != (score75 >= 0)
    result['prediction_flip_rate'] = float(flips.mean())
    result['flip_rate_by_class'] = {str(label): float(flips[labels == label].mean()) for label in (0, 1)}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--split-policy', choices=('official','verified-experimental'), default='official')
    parser.add_argument('--verified-manifest', type=Path, default=Path('outputs/dataset_review_20261211/replacement_dataset/metadata/dataset_candidate.csv'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=Path('data/cache/jpeg_quality'))
    parser.add_argument('--resnet-cache', type=Path, default=Path('data/cache/torch/hub'))
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--execute', action='store_true', help='Explicitly run only after exact split verification')
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error('batch size must be positive')
    if not args.execute:
        parser.error('Preparation only: execution disabled unless --execute is supplied with the verified exact split')
    if args.output.exists():
        parser.error('Output directory exists; refusing overwrite')
    random.seed(42)
    np.random.seed(42)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    started = time.perf_counter()
    # No directory creation, checkpoint access, features or fitting before these gates.
    info = (require_official_split(args.manifest, args.split) if args.split_policy=='official'
            else require_verified_experimental_split(args.manifest, args.split))
    train = load_partition(args.root, args.manifest, args.split, 'train')
    validation = load_partition(args.root, args.manifest, args.split, 'validation')
    from collections import Counter
    all_rows = train + validation
    if Counter(r['category'] for r in all_rows) != {'real': 500, 'text2image': 500}:
        raise ValueError('This experiment requires the verified 500-real/500-text2image dataset')
    if len(train) != 800 or len(validation) != 200:
        raise ValueError('Expected verified 800/200 split')
    with args.verified_manifest.open(newline='', encoding='utf-8-sig') as stream:
        verified = list(csv.DictReader(stream))
    identity = lambda rows: Counter((r['sha256'],r['category'],str(r['label']),r['source_id']) for r in rows)
    if identity(all_rows) != identity(verified) or any(not r['source_id'] for r in all_rows):
        raise ValueError('Supplied manifest does not match verified replacement image identities')
    if {r['source_id'] for r in train} & {r['source_id'] for r in validation}:
        raise ValueError('Source leakage')
    checkpoint = args.resnet_cache/'checkpoints/resnet50-11ad3fa6.pth'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Required checkpoint missing; automatic downloads disabled: {checkpoint}')
    if not digest(checkpoint).startswith('11ad3fa6'):
        raise ValueError('ResNet50 V2 checkpoint hash prefix mismatch')
    import torch
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    args.output.mkdir(parents=True, exist_ok=False)
    run = dict(seed=42, hyperparameters={f:{**FAMILY_SPECS[f], **DEFAULT_FAMILIES[f]} for f in FAMILIES},
               manifest_sha256=digest(args.manifest), split_sha256=digest(args.split), split_metadata=info,
               verified_reference_sha256=digest(args.verified_manifest),
               train_count=len(train), validation_count=len(validation), source_overlap=0,
               pca_scaling_fit='training only, independently for each quality',
               policy='fixed Q90 model scored on Q90/Q75; Q75 refit scored on Q90/Q75; no tuning',
               preprocessing={str(q):preprocessing_config(q) for q in (90,75)}, models={})
    import sklearn
    import torchvision
    import PIL
    run['environment'] = dict(python=platform.python_version(), numpy=np.__version__,
        sklearn=sklearn.__version__, pillow=PIL.__version__, torch=torch.__version__,
        torchvision=torchvision.__version__, cuda=torch.version.cuda, device_requested=args.device,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        resnet_checkpoint_sha256=digest(args.resnet_cache/'checkpoints/resnet50-11ad3fa6.pth'))
    # Fit both conditions before reading validation pixels. Pixel caches shared between SVM families.
    fitted = {}
    with threadpool_limits(limits=1):
        for family in FAMILIES:
            fitted[family] = {}
            for quality in (90,75):
                print(f'Fitting {family} Q{quality}', flush=True)
                tick = time.perf_counter()
                features = cached_features(train, args.root, family, quality, args, 'train')
                feature_seconds = time.perf_counter() - tick
                tick = time.perf_counter()
                model = train_one(family, DEFAULT_FAMILIES[family], {'canonical':features}, train)
                fit_seconds = time.perf_counter() - tick
                reducer=model.steps[0][1]
                fit_samples=int(reducer.n_samples_ if hasattr(reducer,'n_samples_') else reducer.n_samples_seen_)
                if fit_samples!=len(train):raise ValueError('Reducer fit sample count mismatch')
                fit_audit=dict(training_samples=fit_samples,validation_samples_used_for_fit=0,
                    input_features=int(reducer.n_features_in_),components=int(reducer.n_components_) if hasattr(reducer,'n_components_') else None)
                run.setdefault('fit_verification',{}).setdefault(family,{})[str(quality)]=fit_audit
                print(f'Finished {family} Q{quality}: features={feature_seconds:.2f}s fit={fit_seconds:.2f}s', flush=True)
                folder = args.output / family / f'train_q{quality}'
                folder.mkdir(parents=True)
                joblib.dump({'pipeline':model, 'metadata':dict(run=run['manifest_sha256'], quality=quality,
                    preprocessing=preprocessing_config(quality), family=family,fit_verification=fit_audit)}, folder/'model.joblib')
                fitted[family][quality] = (model, folder, feature_seconds, fit_seconds)
                del features
        for family in FAMILIES:
            print(f'Evaluating {family} on paired Q90/Q75 validation views', flush=True)
            tick = time.perf_counter()
            val = {q:cached_features(validation, args.root, family, q, args, 'validation') for q in (90,75)}
            extraction_seconds = time.perf_counter()-tick
            run['models'][family] = {}
            for quality, (model, folder, feature_seconds, fit_seconds) in fitted[family].items():
                tick = time.perf_counter()
                scores = {q:model.decision_function(val[q]) for q in (90,75)}
                scoring_seconds = time.perf_counter()-tick
                metrics = paired_metrics(validation, scores[90], scores[75])
                metrics['runtime_seconds'] = dict(train_features=feature_seconds, fit=fit_seconds,
                    validation_features_shared=extraction_seconds, scoring=scoring_seconds)
                write_json(folder/'metrics.json', metrics)
                with (folder/'predictions.csv').open('x',newline='',encoding='utf-8') as stream:
                    writer=csv.DictWriter(stream,fieldnames=['sample_id','source_id','label','quality','score','prediction'])
                    writer.writeheader()
                    for q in (90,75):
                        for row, score in zip(validation,scores[q]):
                            writer.writerow(dict(sample_id=row['sample_id'],source_id=row['source_id'],label=row['label'],
                                                 quality=q,score=float(score),prediction=int(score>=0)))
                run['models'][family][f'train_q{quality}'] = metrics
            del val
    run['runtime_seconds'] = time.perf_counter()-started
    write_json(args.output/'run.json',run)


if __name__ == '__main__':
    main()
