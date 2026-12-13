"""Rebuild and train the binary AniPrO CLIP experiment from the repository root."""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import time
import argparse
from itertools import combinations
import numpy as np
import torch
from PIL import Image, ImageOps
from experiments.build_jpeg_split import exact_group_assignments, read, write
from experiments.jpeg_quality import require_verified_experimental_split
from artwork_classifier_refactor.artwork_classifier.data.io import sha256, write_json, read_json
from artwork_classifier_refactor.artwork_classifier.data.partition import load_partition
from clip_baseline import finetune as ft, audit, svm
from clip_baseline import __main__ as frozen
from clip_baseline.images import TRAIN_VIEWS, VALIDATION_VIEWS, image_views
from test_workflow.evaluate_test import collect_images, evaluate, metrics

ROOT = Path('.')
RAW = Path('data/raw/filtered_pool/filtered_pool')
TEST = Path('data/raw/independent_test')
REF = 'jpeg_quality_replacement_seed42'
OUT = Path('outputs/clip_replacement_seed42')
REPORT = Path('results/clip_replacement_seed42')
MANIFEST = REPORT / 'dataset.csv'
SPLIT = REPORT / 'split_seed42.csv'
CACHE = Path('data/cache/clip')
BATCH = 8


def prepare():
    reference = Path('data/manifests') / REF / 'dataset.csv'
    refsplit = Path('data/splits') / REF / 'split_seed42.csv'
    require_verified_experimental_split(reference, refsplit)
    rows = read(reference)
    verified = {r['sample_id']: r for r in read(refsplit.parent / 'image_verification.csv')}
    for row in rows:
        path = Path(row['path'])
        if path.parent == RAW / 'text2image' and path.stem.isdigit():
            path = RAW / 'AI_250NEW' / path.name
        row['path'] = path.as_posix()
        if sha256(path) != row['sha256']:
            raise ValueError(f'Changed file: {path}')
    if Counter(Path(r['path']).parent.name for r in rows) != {'real':500,'text2image':250,'AI_250NEW':250}:
        raise ValueError('Unexpected dataset')
    # Keep reference IDs and order even when the local folder differs.
    pixels = [verified[r['sample_id']] for r in rows]
    assignments, details = exact_group_assignments(rows, pixels)
    if assignments != exact_group_assignments(rows, pixels)[0]:
        raise ValueError('Split is not deterministic')
    ids = {r['sample_id']:r['split'] for r in assignments}
    details['matches_jpeg_split'] = ids == {r['sample_id']:r['split'] for r in read(refsplit)}
    details['counts'] = dict(Counter(ids[r['sample_id']]+'/'+Path(r['path']).parent.name for r in rows))
    REPORT.mkdir(parents=True, exist_ok=False)
    write(MANIFEST, rows)
    write(SPLIT, assignments)
    details.update(status='experimental', seed=42, method='exact_group_assignments',
                   manifest_sha256=sha256(MANIFEST), split_sha256=sha256(SPLIT),
                   reference_sha256=sha256(reference))
    write_json(SPLIT.with_suffix('.json'), details)
    print(details)
    OUT.mkdir(parents=True, exist_ok=False)


def partitions():
    info = read_json(SPLIT.with_suffix('.json'))
    if sha256(MANIFEST)!=info['manifest_sha256'] or sha256(SPLIT)!=info['split_sha256']:
        raise ValueError('Modified dataset or split')
    return [load_partition(ROOT, MANIFEST, SPLIT, p) for p in ('train','validation')]


def backbone():
    ft.seed_everything(42)
    visual, transform = ft.load_backbone(CACHE)
    return ft.ClipClassifier(visual), transform


@torch.no_grad()
def cache_prefix():
    train, val = partitions()
    model, transform = backbone()
    model.eval()
    captured = []
    # Use the actual CLIP forward and retain the inputs to its last block.
    hook = model.visual.transformer.resblocks[-1].register_forward_pre_hook(
        lambda module, args: captured.append(args[0].transpose(0,1).contiguous()))
    for part, rows, views in [('train',train,TRAIN_VIEWS),('validation',val,VALIDATION_VIEWS)]:
        tokens, embeddings, batch = [], [], []
        start = time.monotonic()
        for i, row in enumerate(rows,1):
            images = image_views(row['path'], views)
            batch.extend(transform(images[v]) for v in views)
            while len(batch)>=BATCH:
                features = model.visual(torch.stack(batch[:BATCH]))
                embeddings.append(torch.nn.functional.normalize(features, dim=-1))
                tokens.append(captured.pop())
                del batch[:BATCH]
            if i%50==0:
                print(part, i, round(time.monotonic()-start,1), 'seconds')
        if batch:
            raise ValueError('Incomplete batch')
        torch.save(dict(tokens=torch.cat(tokens), frozen=torch.cat(embeddings),
                        ids=[r['sample_id'] for r in rows], views=views,
                        split=sha256(SPLIT), manifest=sha256(MANIFEST)), OUT / (part+'.pt'))
    hook.remove()


def check_test():
    rows = collect_images(TEST)
    if Counter(r['source_folder'] for r in rows) != {'AI':100,'real':100}:
        raise ValueError('Expected 100 AI and 100 real test images')
    ref = read(Path('data/splits') / REF / 'image_verification.csv')
    files = {r['sha256'] for r in ref}
    pixels = {r['decoded_rgb_sha256'] for r in ref}
    checks = []
    for row in rows:
        path = row['path']
        digest = sha256(path)
        with Image.open(path) as im:
            fmt = im.format
            rgb = ImageOps.exif_transpose(im)
            if 'A' in rgb.getbands() or 'transparency' in rgb.info:
                rgba = rgb.convert('RGBA')
                rgb = Image.new('RGB', rgba.size, 'white')
                rgb.paste(rgba, mask=rgba.getchannel('A'))
            rgb = rgb.convert('RGB')
            h = hashlib.sha256(f'{rgb.width}x{rgb.height}:'.encode())
            h.update(rgb.tobytes())
        if digest in files or h.hexdigest() in pixels:
            raise ValueError(f'Duplicate test image: {path}')
        files.add(digest)
        pixels.add(h.hexdigest())
        checks.append(dict(sample_id=row['sample_id'], label=row['label'], format=fmt,
                           sha256=digest, decoded_rgb_sha256=h.hexdigest()))
    print(Counter((r['label'],r['format']) for r in checks))
    write(REPORT / 'test_verification.csv',checks)


class LastBlock(torch.nn.Module):
    """Train exactly the unfrozen suffix with cached FP32 inputs."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def features(self, tokens):
        visual = self.model.visual
        hidden = visual.transformer.resblocks[-1](tokens.transpose(0,1).contiguous())
        return torch.nn.functional.normalize(visual.ln_post(hidden[0]) @ visual.proj, dim=-1)

    def forward(self, tokens):
        return self.model.head(self.features(tokens)).squeeze(-1)


def cached(part, rows, views):
    data = torch.load(OUT / (part+'.pt'), map_location='cpu', weights_only=True)
    if (data['ids'] != [r['sample_id'] for r in rows] or data['views'] != views
            or data['split'] != sha256(SPLIT) or data['manifest'] != sha256(MANIFEST)):
        raise ValueError('Cache and split mismatch')
    return data['tokens'], data['frozen']


def by_view(features, views):
    return {v:features[i::len(views)].numpy() for i,v in enumerate(views)}


def fit():
    train, val = partitions()
    x, base = cached('train', train, TRAIN_VIEWS)
    weights, balance = audit.training_weights(train, None)
    shared = dict(dataset=audit.dataset_audit(train,val,None), training_balance=balance)
    config = dict(seed=42, epochs=5, batch_size=BATCH, mode='last-block', block_lr=1e-5,
                  head_lr=1e-3, weight_decay=0.01, device_used='cpu', precision='float32',
                  training_views=list(TRAIN_VIEWS), split_sha256=sha256(SPLIT),
                  manifest_sha256=sha256(MANIFEST), checkpoint_selection='fixed final epoch',
                  versions={p:ft.version(p) for p in ('torch','torchvision','numpy','scipy','scikit-learn','Pillow','clip')})
    model, transform = backbone()
    suffix = LastBlock(model)
    with torch.no_grad():
        # Check the suffix against the original visual forward before optimization.
        restored = torch.cat([suffix.features(batch) for batch in x.split(BATCH)])
        torch.testing.assert_close(restored,base,rtol=1e-5,atol=1e-6)
        config['max_abs_frozen_embedding_error'] = (restored-base).abs().max().item()
        print('Frozen feature check', config['max_abs_frozen_embedding_error'])
    lr = frozen.fit_head(by_view(base,TRAIN_VIEWS),train,weights)
    print('Fitted frozen CLIP logistic regression')
    dataset = torch.utils.data.TensorDataset(
        x, torch.tensor([int(r['label']) for r in train]).repeat_interleave(len(TRAIN_VIEWS)),
        torch.tensor(weights).repeat_interleave(len(TRAIN_VIEWS)))
    loader = ft.DataLoader(dataset, batch_size=BATCH, shuffle=True,
                           generator=torch.Generator().manual_seed(42))
    optimizer = ft.make_optimizer(model,config['block_lr'],config['head_lr'],config['weight_decay'])
    folder = OUT / 'last_logistic'
    folder.mkdir()
    checkpoint = folder / 'last.pt'
    write_json(folder / 'config.json',config)
    write_json(folder / 'parameters.json',model.parameter_report())
    history = []
    for epoch in range(1,config['epochs']+1):
        start = time.monotonic()
        loss = ft.train_epoch(suffix,loader,optimizer,torch.device('cpu'))
        history.append(dict(epoch=epoch,train_weighted_bce=loss,seconds=time.monotonic()-start))
        ft.atomic_checkpoint(checkpoint,ft.checkpoint_payload(model,config,epoch))
        write_json(folder / 'history.json',history)
        print(history[-1])
    payload, digest = svm.load_last_block(checkpoint)
    ft.restore_checkpoint(model,payload)
    suffix.eval().requires_grad_(False)
    tuned = torch.cat([suffix.features(batch) for batch in x.split(BATCH)])
    head = svm.fit_svm(by_view(tuned,TRAIN_VIEWS),train,weights)
    print('Fitted linear SVM')
    vx, vbase = cached('validation', val, VALIDATION_VIEWS)
    vf = torch.cat([suffix.features(batch) for batch in vx.split(BATCH)])
    images = [transform(img) for r in val[:BATCH] for img in image_views(r['path'],VALIDATION_VIEWS).values()]
    direct = model(torch.stack(images[:BATCH]))
    torch.testing.assert_close(suffix(vx[:BATCH]),direct,rtol=1e-5,atol=1e-6)
    scores = {v:frozen.ai_scores(lr,z) for v,z in by_view(vbase,VALIDATION_VIEWS).items()}
    common = {k:config[k] for k in ('split_sha256','manifest_sha256','training_views','versions','device_used')}
    frozen.save_run(OUT/'frozen_logistic',lr,dict(**shared,run=common,
                    validation=audit.validation_audit(val,scores,None)),val,scores,None)
    scores = by_view(torch.sigmoid(model.head(vf).flatten()),VALIDATION_VIEWS)
    records = []
    for i,r in enumerate(val):
        item = {k:r[k] for k in ('sample_id','source_id','category','label','format')}
        for v,s in scores.items():
            item[v+'_ai_score'] = float(s[i])
            item[v+'_prediction'] = int(s[i]>=0.5)
        records.append(item)
    write(folder/'predictions.csv',records)
    write_json(folder/'metrics.json',dict(**shared,run=config,validation=audit.validation_audit(val,scores,None)))
    scores = {v:head.decision_function(z) for v,z in by_view(vf,VALIDATION_VIEWS).items()}
    run = dict(**common,checkpoint_sha256=digest,checkpoint=str(checkpoint),checkpoint_epoch=payload['epoch'],
               classifier=dict(type='SVC',kernel='linear',C=svm.SVM_C,threshold=svm.SVM_THRESHOLD),
               training_embeddings=len(tuned),image_config=ft.IMAGE_CONFIG,jpeg_history=ft.JPEG_HISTORY)
    svm.save_run(OUT/'last_svm',head,dict(**shared,run=run,
                 validation=audit.validation_audit(val,scores,None,threshold=0.0)),val,scores)
    for name in ('frozen_logistic','last_logistic','last_svm'):
        print(name, read_json(OUT/name/'metrics.json')['validation']['canonical'])


def test():
    checkpoint = OUT/'last_logistic/last.pt'
    specs = [dict(name='frozen_logistic',kind='clip_json',path=OUT/'frozen_logistic/model.json'),
             dict(name='last_logistic',kind='clip_checkpoint',path=checkpoint),
             dict(name='last_svm',kind='clip_svm',path=OUT/'last_svm/model.joblib',checkpoint=checkpoint)]
    expected = {r['sample_id']:r['sha256'] for r in read(REPORT/'test_verification.csv')}
    if {r['sample_id']:sha256(r['path']) for r in collect_images(TEST)} != expected:
        raise ValueError('Test set changed')
    report = evaluate(TEST,specs,OUT/'independent_test',device='cpu',cache_dir=CACHE,batch_size=BATCH)
    for name,record in report['models'].items():
        print(name,record['views']['canonical'])


def paired_errors(predictions):
    """Compare classifiers image by image on the primary view."""
    groups = defaultdict(lambda: defaultdict(set))
    for row in predictions:
        if row['view'] == 'canonical':
            errors = groups[row['split']][row['model']]
            if row['label'] != row['prediction']:
                errors.add(row['sample_id'])
    pairs = []
    for part, models in groups.items():
        for first, second in combinations(models, 2):
            a, b = models[first], models[second]
            pairs.append(dict(split=part, first=first, second=second,
                              corrected_by_second=len(a - b), new_errors=len(b - a),
                              both_wrong=len(a & b), both_correct=200 - len(a | b)))
    return pairs


def summarize():
    test = read(OUT/'independent_test/predictions.csv')
    metadata = {r['sample_id']:r for r in read(REPORT/'test_verification.csv')}
    test_report = read_json(OUT/'independent_test/metrics.json')
    validation = {r['sample_id']:r for r in partitions()[1]}
    results, groups, predictions = [], [], []
    if len(test)!=3000:
        raise ValueError('Incomplete test results')
    for model in ('frozen_logistic','last_logistic','last_svm'):
        folder = OUT/model
        values = read(folder/'predictions.csv')
        report = read_json(folder/'metrics.json')
        threshold = 0 if model=='last_svm' else 0.5
        field = '_decision_score' if model=='last_svm' else '_ai_score'
        for part,source in [('validation',validation),('independent_test',metadata)]:
            for view in VALIDATION_VIEWS:
                if part=='validation':
                    rows = [(r['sample_id'],int(r['label']),float(r[view+field]),int(r[view+'_prediction'])) for r in values]
                    old = report['validation']
                    recorded = old['canonical'] if view=='canonical' else old['paired_stress_tests'][view]['metrics']
                    auc = recorded['roc_auc']
                else:
                    rows = [(r['sample_id'],int(r['true_label']),float(r['score']),int(r['prediction']))
                            for r in test if r['model']==model and r['view']==view]
                    recorded = test_report['models'][model]['views'][view]
                    auc = recorded['auroc']
                if len(rows)!=200 or set(source)!={r[0] for r in rows}:
                    raise ValueError('Prediction membership changed')
                rates = defaultdict(list)
                for sid,label,score,pred in rows:
                    fmt = source[sid]['format']
                    if int(source[sid]['label'])!=label or int(score>=threshold)!=pred:
                        raise ValueError('Label or threshold mismatch')
                    predictions.append(dict(split=part,model=model,view=view,sample_id=sid,
                                            format=fmt,label=label,score=score,threshold=threshold,prediction=pred))
                    rates[label,fmt].append(pred)
                for (label,fmt),p in sorted(rates.items()):
                    groups.append(dict(split=part,model=model,view=view,true_class='AI' if label else 'real',
                                       format=fmt,count=len(p),predicted_ai=sum(p),predicted_ai_rate=np.mean(p)))
                _,labels,scores,preds = zip(*rows)
                m = metrics(np.array(labels),np.array(preds),np.array(scores))
                np.testing.assert_allclose([m['accuracy'],m['balanced_accuracy'],m['auroc']],
                                           [recorded['accuracy'],recorded['balanced_accuracy'],auc],atol=1e-12)
                (tn,fp),(fn,tp) = m.pop('confusion_matrix_true_rows_predicted_columns_real_ai')
                row = dict(split=part,model=model,view=view,**m,tn=tn,fp=fp,fn=fn,tp=tp)
                results.append(row)
                if view=='canonical':
                    print(row)
                    print([(k,sum(v),len(v)) for k,v in rates.items()])
    write(REPORT/'comparison.csv',results)
    write(REPORT/'by_format.csv',groups)
    write(REPORT/'predictions.csv',predictions)
    write(REPORT/'paired_errors.csv',paired_errors(predictions))
    for filename in ('config.json','history.json','parameters.json'):
        write_json(REPORT/filename,read_json(OUT/'last_logistic'/filename))
    write_json(REPORT/'models.json',{str(p.as_posix()):sha256(p) for p in
               (OUT/'last_logistic/last.pt',OUT/'frozen_logistic/model.json',OUT/'last_svm/model.joblib')})
    write_json(REPORT/'dataset_audit.json',dict(dataset=report['dataset'],training_balance=report['training_balance']))


def main():
    global OUT, REPORT, MANIFEST, SPLIT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare','check','fit','test','summarize','all'])
    parser.add_argument('--name', default='clip_replacement_seed42')
    args = parser.parse_args()
    if not args.name.replace('_','').isalnum():
        parser.error('Use only letters, digits and underscores in the run name')
    OUT = Path('outputs') / args.name
    REPORT = Path('results') / args.name
    MANIFEST = REPORT / 'dataset.csv'
    SPLIT = REPORT / 'split_seed42.csv'
    if args.stage in ('prepare','all'):
        prepare()
        cache_prefix()
    for name, action in [('check',check_test),('fit',fit),('test',test),('summarize',summarize)]:
        if args.stage in (name,'all'):
            action()


if __name__ == '__main__':
    main()
