"""Create the independently authorized, verified experimental JPEG split."""
import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
import sklearn
from PIL import Image, ImageOps
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.model_selection import StratifiedGroupKFold

from experiments.jpeg_quality import digest, require_verified_experimental_split
from artwork_classifier_refactor.artwork_classifier.data.partition import load_partition


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))


def write(path, rows):
    with path.open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def exact_group_assignments(rows, audit, seed=42):
    """Seeded SGKF with minimum-change integer repair for exact class counts."""
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    seen={}
    for i,(row,record) in enumerate(zip(rows,audit)):
        for field,value in [('source',row['source_id']),('group',row['group_id']),('bytes',row['sha256']),('pixels',record['decoded_rgb_sha256'])]:
            if not value:raise ValueError(f'Missing leakage identity: {field}')
            if (field,value) in seen:parent[find(i)]=find(seen[field,value])
            seen[field,value]=i
    roots=[find(i) for i in range(len(rows))]
    unique=sorted(set(roots));index={group:i for i,group in enumerate(unique)}
    groups=np.array([index[group] for group in roots])
    _,initial=next(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(np.zeros(len(rows)),[r['category'] for r in rows],groups))
    initial_groups=set(groups[initial]);counts=np.zeros((2,len(unique)))
    for row,group in zip(rows,groups):counts[int(row['label']),group]+=1
    size=counts.sum(axis=0)
    cost=np.array([-size[g] if g in initial_groups else size[g] for g in range(len(unique))])
    cost+=np.random.default_rng(seed).random(len(unique))*1e-6
    result=milp(cost,integrality=np.ones(len(unique)),bounds=Bounds(0,1),
                constraints=LinearConstraint(counts,[100,100],[100,100]),options={'mip_rel_gap':0.0})
    if not result.success:raise ValueError(f'Exact group-stratified split infeasible: {result.message}')
    selected=np.rint(result.x).astype(bool)
    if not np.array_equal(counts@selected,[100,100]):raise ValueError('Invalid integer solution')
    group_names={g:hashlib.sha256('|'.join(sorted(r['sample_id'] for r,k in zip(rows,groups) if k==g)).encode()).hexdigest()[:20] for g in range(len(unique))}
    assignments=[dict(sample_id=r['sample_id'],split='validation' if selected[g] else 'train',leakage_group=group_names[g]) for r,g in zip(rows,groups)]
    return assignments,dict(initial_validation_count=len(initial),initial_validation_categories=dict(Counter(rows[i]['category'] for i in initial)),
                            changed_image_assignments=sum((i in set(initial))!=bool(selected[g]) for i,g in enumerate(groups)),leakage_groups=len(unique))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--manifest-dir',type=Path,required=True)
    parser.add_argument('--split-dir',type=Path,required=True)
    args=parser.parse_args()
    if args.manifest_dir.exists() or args.split_dir.exists():raise FileExistsError('Refusing to replace existing split artifacts')
    rows=sorted(read(args.candidate),key=lambda r:r['path'])
    if Counter(r['category'] for r in rows)!={'real':500,'text2image':500}:raise ValueError('Expected 500 real + 500 text2image')
    if len({r['sample_id'] for r in rows})!=1000:raise ValueError('Duplicate sample IDs')
    audit=[]
    for i,row in enumerate(rows,1):
        path=args.root/row['path']
        if digest(path)!=row['sha256']:raise ValueError(f'Changed image: {path}')
        with Image.open(path) as original:
            image=ImageOps.exif_transpose(original)
            if 'A' in image.getbands() or 'transparency' in image.info:
                rgba=image.convert('RGBA');rgb=Image.new('RGB',rgba.size,'white');rgb.paste(rgba,mask=rgba.getchannel('A'))
            else:rgb=image.convert('RGB')
            pixel_hash=hashlib.sha256(f'{rgb.width}x{rgb.height}:'.encode())
            # Bound temporary byte allocations for the 110-megapixel original image.
            for y in range(0,rgb.height,128):pixel_hash.update(rgb.crop((0,y,rgb.width,min(y+128,rgb.height))).tobytes())
            audit.append(dict(sample_id=row['sample_id'],source_id=row['source_id'],sha256=row['sha256'],decoded_rgb_sha256=pixel_hash.hexdigest()))
            del rgb,image
        if i%50==0:print(f'Verified file and decoded RGB identity: {i}/1000',flush=True)
    assignments,details=exact_group_assignments(rows,audit)
    if assignments!=exact_group_assignments(rows,audit)[0]:raise ValueError('Split not reproducible')
    lookup={a['sample_id']:a['split'] for a in assignments}
    overlaps={}
    for name,records,field in [('source_id',rows,'source_id'),('sha256',rows,'sha256'),('decoded_rgb_sha256',audit,'decoded_rgb_sha256')]:
        parts={part:{r[field] for r in records if lookup[r['sample_id']]==part} for part in ('train','validation')}
        overlaps[name]=len(parts['train']&parts['validation'])
    if any(overlaps.values()):raise ValueError(f'Leakage found: {overlaps}')
    args.manifest_dir.mkdir(parents=True);args.split_dir.mkdir(parents=True)
    manifest=args.manifest_dir/'dataset.csv';split=args.split_dir/'split_seed42.csv';audit_path=args.split_dir/'image_verification.csv'
    write(manifest,rows);write(split,assignments);write(audit_path,audit)
    shutil.copy2(args.candidate.parent/'provenance.csv',args.manifest_dir/'provenance.csv')
    info=dict(status='verified_experimental',purpose='independent_controlled_jpeg_quality',provenance_confirmed=True,
        teammate_official_split=False,user_authorized_independent_split=True,seed=42,
        method='StratifiedGroupKFold first fold, followed by minimum changed-image MILP repair to exact 100/100 validation; seeded tiny tie-breaking costs',
        manifest_sha256=digest(manifest),split_sha256=digest(split),image_verification_file=audit_path.name,image_verification_sha256=digest(audit_path),
        candidate_manifest_sha256=digest(args.candidate),counts=dict(Counter(f"{lookup[r['sample_id']]}/{r['category']}" for r in rows)),
        cross_partition_overlap=overlaps,duplicate_file_count=1000-len({r['sha256'] for r in rows}),duplicate_decoded_rgb_count=1000-len({r['decoded_rgb_sha256'] for r in audit}),
        source_groups=len({r['source_id'] for r in rows}),split_reproducibility_checked=True,
        upstream_revision='6741e22575b54f951881161506c48cb3665135d5',
        upstream_content_scope='Filename/source mapping verified for all; upstream byte/pixel identity verified for prior 15-image sample only, not all 1000.',
        python=__import__('platform').python_version(),numpy=np.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,
        builder_sha256=digest(Path(__file__)),**details)
    with split.with_suffix('.json').open('x') as stream:json.dump(info,stream,indent=2)
    require_verified_experimental_split(manifest,split)
    for part in ('train','validation'):load_partition(args.root,manifest,split,part)
    print(json.dumps(info,indent=2),flush=True)


if __name__=='__main__':main()
