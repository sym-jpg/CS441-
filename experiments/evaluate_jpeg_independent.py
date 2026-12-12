"""Inference-only paired JPEG evaluation of the six existing SVM bundles.

Requires a separately reviewed complete test manifest. No fitting or downloads.
"""
import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from experiments.jpeg_quality import FAMILIES, cached_features, digest, paired_metrics, preprocessing_config, require_verified_experimental_split
from experiments.diagnose_jpeg_formats import read, write_csv, write_json


def decoded_hash(path):
    """Same EXIF/white-RGB identity convention as the experimental split audit."""
    with Image.open(path) as source:
        image=ImageOps.exif_transpose(source)
        if 'A' in image.getbands() or 'transparency' in image.info:
            rgba=image.convert('RGBA');rgb=Image.new('RGB',rgba.size,'white');rgb.paste(rgba,mask=rgba.getchannel('A'))
        else:rgb=image.convert('RGB')
        hasher=hashlib.sha256(f'{rgb.width}x{rgb.height}:'.encode())
        for y in range(0,rgb.height,128):hasher.update(rgb.crop((0,y,rgb.width,min(y+128,rgb.height))).tobytes())
        return hasher.hexdigest()


def complete_test_manifest(path,expected_count,expected_human):
    meta=json.loads(path.with_suffix('.json').read_text())
    if meta.get('status')!='complete_verified_independent_test' or meta.get('completeness_reviewed') is not True:
        raise ValueError('A reviewed complete independent test manifest is required; partial sets are refused')
    if meta.get('manifest_sha256')!=digest(path):raise ValueError('Test manifest checksum mismatch')
    rows=read(path)
    if len(rows)!=expected_count or meta.get('expected_count')!=expected_count:
        raise ValueError('Independent test count differs from the complete-set expectation')
    counts=Counter(int(r['label']) for r in rows)
    if counts!={0:expected_human,1:expected_count-expected_human} or not 0<expected_human<expected_count:
        raise ValueError('Independent test class counts do not match the declared protocol')
    if len({r['sample_id'] for r in rows})!=len(rows):raise ValueError('Duplicate test sample IDs')
    for row in rows:
        if not row['sha256'] or not row['path']:raise ValueError('Test image identity is missing')
        row.setdefault('source_id','')
        row.setdefault('category','real' if int(row['label'])==0 else 'AI')
    return rows,meta


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-root',type=Path,required=True)
    parser.add_argument('--test-manifest',type=Path,required=True)
    parser.add_argument('--expected-count',type=int,required=True)
    parser.add_argument('--expected-human',type=int,required=True)
    parser.add_argument('--models-root',type=Path,default=Path('outputs/jpeg_quality_replacement_seed42_run1'))
    parser.add_argument('--training-results',type=Path,default=Path('results/jpeg_quality_replacement_seed42_run1'))
    parser.add_argument('--reference-manifest',type=Path,default=Path('data/manifests/jpeg_quality_replacement_seed42/dataset.csv'))
    parser.add_argument('--reference-split',type=Path,default=Path('data/splits/jpeg_quality_replacement_seed42/split_seed42.csv'))
    parser.add_argument('--cache',type=Path,default=Path('data/cache/jpeg_independent_six_models'))
    parser.add_argument('--resnet-cache',type=Path,default=Path('data/cache/torch/hub'))
    parser.add_argument('--device',choices=('cpu','cuda','auto'),default='auto')
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args(argv)
    if not args.execute:parser.error('Prepared command only; --execute is required after complete-set review')
    if args.output.exists():raise FileExistsError('Refusing to overwrite independent results')
    if args.batch_size<1:raise ValueError('Batch size must be positive')
    started=time.perf_counter()
    rows,complete_meta=complete_test_manifest(args.test_manifest,args.expected_count,args.expected_human)
    split_meta=require_verified_experimental_split(args.reference_manifest,args.reference_split)
    reference=read(args.reference_manifest)
    reference_bytes={r['sha256'] for r in reference};reference_sources={r['source_id'] for r in reference}
    reference_pixels={r['decoded_rgb_sha256'] for r in read(args.reference_split.parent/split_meta['image_verification_file'])}
    seen_bytes=set();seen_pixels=set()
    for row in rows:
        path=(args.test_root/row['path']).resolve()
        if not path.is_relative_to(args.test_root.resolve()):raise ValueError('Test path escapes its root')
        if digest(path)!=row['sha256']:raise ValueError('Test image checksum mismatch')
        if row['sha256'] in reference_bytes or row['sha256'] in seen_bytes:raise ValueError('Duplicate bytes in test or with AniPrO reference')
        pixels=decoded_hash(path)
        if pixels in reference_pixels or pixels in seen_pixels:raise ValueError('Duplicate pixels in test or with AniPrO reference')
        if row['source_id'] and row['source_id'] in reference_sources:raise ValueError('Source-ID overlap with AniPrO reference')
        seen_bytes.add(row['sha256']);seen_pixels.add(pixels)
        with Image.open(path) as image:row['original_format']=image.format
    run=json.loads((args.models_root/'run.json').read_text())
    audit=json.loads((args.training_results/'artifact_audit.json').read_text())
    checkpoint=args.resnet_cache/'checkpoints/resnet50-11ad3fa6.pth'
    if not checkpoint.is_file() or digest(checkpoint)!=run['environment']['resnet_checkpoint_sha256']:
        raise ValueError('Matching local ResNet checkpoint is required; automatic downloads disabled')
    bundles={};model_hashes={}
    for family in FAMILIES:
        for train_q in (90,75):
            path=args.models_root/family/f'train_q{train_q}'/'model.joblib'
            key=path.resolve().relative_to(Path.cwd().resolve()).as_posix()
            sha=digest(path)
            if key not in audit or audit[key]['sha256']!=sha:raise ValueError('Existing model hash differs from sealed training artifacts')
            bundle=joblib.load(path);meta=bundle['metadata']
            if (meta['family'],meta['quality'],meta['preprocessing'])!=(family,train_q,preprocessing_config(train_q)):
                raise ValueError('Model/preprocessing compatibility mismatch')
            bundles[family,train_q]=bundle;model_hashes[key]=sha
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    torch.manual_seed(42);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    results={};records=[]
    with threadpool_limits(limits=1):
        for families in (('pixel_baseline','pixel_rbf'),('resnet_rbf',)):
            # Reuse one feature array per representation/quality across fixed models.
            values={q:cached_features(rows,args.test_root,families[0],q,args,'independent_test') for q in (90,75)}
            for family in families:
                results[family]={}
                for train_q in (90,75):
                    pipeline=bundles[family,train_q]['pipeline']
                    scores={q:pipeline.decision_function(values[q]) for q in (90,75)}
                    results[family][f'train_q{train_q}']=paired_metrics(rows,scores[90],scores[75])
                    for q in (90,75):
                        for row,score in zip(rows,scores[q]):
                            records.append(dict(sample_id=row['sample_id'],label=row['label'],source_id=row['source_id'],original_format=row['original_format'],
                                model=family,train_quality=train_q,test_quality=q,score=float(score),prediction=int(score>=0)))
            del values
    for key,sha in model_hashes.items():
        if digest(Path(key))!=sha:raise ValueError('Trained model was modified')
    args.output.mkdir(parents=True,exist_ok=False)
    write_csv(args.output/'predictions.csv',records)
    write_json(args.output/'metrics.json',dict(models=results,model_sha256=model_hashes,test_manifest_sha256=digest(args.test_manifest),
        completeness_metadata=complete_meta,expected_count=args.expected_count,expected_human=args.expected_human,
        source_ids_present=sum(bool(r['source_id']) for r in rows),source_scope='Only provided source IDs are checked; missing provenance is not proof of source independence.',
        duplicate_byte_overlap=0,duplicate_pixel_overlap=0,decision_threshold=0,training=False,tuning=False,
        runtime_seconds=time.perf_counter()-started))


if __name__=='__main__':main()
