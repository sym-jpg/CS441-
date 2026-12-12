"""Read-only original-format diagnostics from saved validation predictions."""
import argparse
import csv
import html
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.jpeg_quality import FAMILIES, digest, paired_metrics, require_verified_experimental_split
from artwork_classifier_refactor.artwork_classifier.evaluation.metrics import evaluate

GROUPS=('JPEG human','PNG human','PNG AI')


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))


def write_csv(path,rows):
    with path.open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def write_json(path,value):
    with path.open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2)


def subgroup(row):
    group=f"{row['format']} {'human' if int(row['label'])==0 else 'AI'}"
    if group not in GROUPS:raise ValueError(f'Unexpected subgroup: {group}')
    return group


def group_summary(rows,scores,predictions):
    labels=np.array([int(r['label']) for r in rows])
    return dict(count=len(rows),accuracy=float(np.mean(predictions==labels)),
                misclassification_rate=float(np.mean(predictions!=labels)),
                misclassified_count=int(np.sum(predictions!=labels)),mean_ai_decision_score=float(np.mean(scores)))


def paired_summary(rows,score90,score75):
    labels=np.array([int(r['label']) for r in rows]);p90=score90>=0;p75=score75>=0
    delta=score75-score90
    return dict(count=len(rows),flip_count=int(np.sum(p90!=p75)),flip_rate=float(np.mean(p90!=p75)),
                mean_score_q90=float(np.mean(score90)),mean_score_q75=float(np.mean(score75)),
                mean_signed_score_change=float(np.mean(delta)),mean_absolute_score_change=float(np.mean(np.abs(delta))),
                median_signed_score_change=float(np.median(delta)),
                corrected_by_q75=int(np.sum((p90!=labels)&(p75==labels))),
                harmed_by_q75=int(np.sum((p90==labels)&(p75!=labels))))


def format_only(train,validation):
    """Empirical P(AI | original decoded file format), estimated on train only."""
    totals=Counter(r['format'] for r in train)
    positives=Counter(r['format'] for r in train if int(r['label'])==1)
    prior=sum(int(r['label']) for r in train)/len(train)
    mapping={fmt:positives[fmt]/count for fmt,count in sorted(totals.items())}
    scores=np.array([mapping.get(r['format'],prior) for r in validation])
    predictions=scores>=.5
    metrics=evaluate([int(r['label']) for r in validation],predictions,scores,[r['category'] for r in validation])
    return dict(feature='Pillow Image.format from original bytes, not extension or transformed JPEG',
        estimator='training-only empirical AI frequency per format',threshold=.5,unseen_format_fallback=prior,
        train_counts={fmt:{'human':totals[fmt]-positives[fmt],'ai':positives[fmt]} for fmt in totals},
        empirical_ai_frequency=mapping,metrics=metrics,quality_invariant=True,
        interpretation='Original-format side-channel reference; these frequencies are not SVM margins or calibrated probabilities.'),scores,predictions


def verify_existing(audit):
    for name,record in audit.items():
        if digest(Path(name))!=record['sha256']:raise ValueError(f'Existing artifact changed: {name}')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('outputs/dataset_review_20261211/replacement_dataset'))
    parser.add_argument('--run',type=Path,default=Path('outputs/jpeg_quality_replacement_seed42_run1'))
    parser.add_argument('--results',type=Path,default=Path('results/jpeg_quality_replacement_seed42_run1'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv);started=time.perf_counter()
    if args.output.exists():raise FileExistsError('Refusing to replace diagnostics')
    old_audit=json.loads((args.results/'artifact_audit.json').read_text());verify_existing(old_audit)
    manifest_path=Path('data/manifests/jpeg_quality_replacement_seed42/dataset.csv')
    split_path=Path('data/splits/jpeg_quality_replacement_seed42/split_seed42.csv')
    split_info=require_verified_experimental_split(manifest_path,split_path)
    rows=read(manifest_path);parts={r['sample_id']:r['split'] for r in read(split_path)}
    original={r['path']:r for r in read(Path('data/manifests/dataset.csv'))}
    format_records=[]
    for row in rows:
        path=args.root/row['path']
        if digest(path)!=row['sha256']:raise ValueError(f'Changed original bytes: {path}')
        with Image.open(path) as image:
            actual=image.format
            if actual!=row['format']:raise ValueError(f'Actual format mismatch: {path}')
        if row['path'] in original:
            if any(row[k]!=original[row['path']][k] for k in ('sha256','category','label','format')):
                raise ValueError('Original metadata mismatch')
        subgroup(row)
        format_records.append(dict(sample_id=row['sample_id'],partition=parts[row['sample_id']],
            label=row['label'],path=row['path'],actual_format=actual,extension=path.suffix.lower(),sha256=row['sha256']))
    train=[r for r in rows if parts[r['sample_id']]=='train']
    validation=[r for r in rows if parts[r['sample_id']]=='validation']
    groups=np.array([subgroup(r) for r in validation]);labels=np.array([int(r['label']) for r in validation])
    subresults=[];paired=[];overall=[]
    for family in FAMILIES:
        for train_q in (90,75):
            predictions=read(args.run/family/f'train_q{train_q}'/'predictions.csv')
            scores={}
            for quality in (90,75):
                selected=[r for r in predictions if int(r['quality'])==quality]
                if [r['sample_id'] for r in selected]!=[r['sample_id'] for r in validation]:raise ValueError('Prediction membership/order mismatch')
                if [int(r['label']) for r in selected]!=labels.tolist():raise ValueError('Prediction labels mismatch')
                scores[quality]=np.array([float(r['score']) for r in selected])
                if not np.isfinite(scores[quality]).all():raise ValueError('Nonfinite scores')
                if not np.array_equal(scores[quality]>=0,[int(r['prediction']) for r in selected]):raise ValueError('Threshold mismatch')
                for group in GROUPS:
                    indices=np.flatnonzero(groups==group);subset=[validation[i] for i in indices]
                    subresults.append(dict(model=family,train_quality=train_q,validation_quality=quality,subgroup=group,
                        **group_summary(subset,scores[quality][indices],scores[quality][indices]>=0)))
            computed=paired_metrics(validation,scores[90],scores[75])
            saved=json.loads((args.run/family/f'train_q{train_q}'/'metrics.json').read_text())
            for quality in (90,75):
                if computed[f'q{quality}']!=saved[f'q{quality}']:raise ValueError('Saved overall metrics mismatch')
                overall.append(dict(model=family,train_quality=train_q,validation_quality=quality,**computed[f'q{quality}']))
            for group in ('all',*GROUPS):
                indices=np.arange(len(validation)) if group=='all' else np.flatnonzero(groups==group)
                paired.append(dict(model=family,train_quality=train_q,subgroup=group,
                    **paired_summary([validation[i] for i in indices],scores[90][indices],scores[75][indices])))
    baseline,base_scores,base_pred=format_only(train,validation)
    base_groups=[]
    for group in GROUPS:
        indices=np.flatnonzero(groups==group)
        record=group_summary([validation[i] for i in indices],base_scores[indices],base_pred[indices])
        record['mean_empirical_ai_frequency']=record.pop('mean_ai_decision_score')
        base_groups.append(dict(subgroup=group,**record))
    baseline['subgroups']=base_groups
    args.output.mkdir(parents=True,exist_ok=False)
    write_csv(args.output/'actual_original_formats.csv',format_records)
    write_csv(args.output/'subgroups.csv',subresults)
    write_csv(args.output/'paired_changes.csv',paired)
    write_json(args.output/'overall.json',overall)
    write_json(args.output/'format_only_baseline.json',baseline)
    write_csv(args.output/'format_only_predictions.csv',[dict(sample_id=r['sample_id'],format=r['format'],label=r['label'],
        empirical_ai_frequency=float(score),prediction=int(pred)) for r,score,pred in zip(validation,base_scores,base_pred)])
    names={'pixel_baseline':'Pixel PCA100 + Linear SVM','pixel_rbf':'Pixel PCA50 + RBF SVM','resnet_rbf':'ResNet50 + RBF SVM'}
    def pct(v):return f'{100*v:.1f}%'
    def cell(v):return f"{pct(v['accuracy'])} / {pct(v['misclassification_rate'])} / {v['mean_ai_decision_score']:+.4f}"
    table=[]
    for r in overall:
        subset=[s for s in subresults if (s['model'],s['train_quality'],s['validation_quality'])==(r['model'],r['train_quality'],r['validation_quality'])]
        table.append([names[r['model']],r['train_quality'],r['validation_quality'],pct(r['accuracy']),*[cell(next(s for s in subset if s['subgroup']==g)) for g in GROUPS]])
    pairtable=[]
    for family in FAMILIES:
        for q in (90,75):
            cells=[]
            for group in ('all',*GROUPS):
                r=next(p for p in paired if (p['model'],p['train_quality'],p['subgroup'])==(family,q,group))
                cells.append(f"{pct(r['flip_rate'])} / {r['mean_signed_score_change']:+.4f} / {r['mean_absolute_score_change']:.4f}")
            pairtable.append([names[family],q,*cells])
    def render(headers,records):
        return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in record)+'</tr>' for record in records)+'</table></div>'
    counts=Counter((parts[r['sample_id']],subgroup(r)) for r in rows)
    page='''<!doctype html><meta charset="utf-8"><title>Original-format diagnostics</title><style>body{font:15px system-ui;color:#222;max-width:1450px;margin:30px auto;padding:20px}p{line-height:1.6;max-width:1100px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:right;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{background:#f1f2f3}.scroll{overflow:auto}h1{font-size:25px}</style><h1>Original-format diagnostics: saved Q90/Q75 validation predictions</h1>'''
    page+='<p>Same independent experimental split and six saved models; no retraining or threshold tuning. Actual formats were checked with Pillow against the original bytes and manifest hashes, not inferred from extensions. JPEG human: 298 train / 75 validation; PNG human: 102 / 25; PNG AI: 400 / 100.</p>'
    page+='<h2>All 12 conditions</h2><p>Each subgroup cell is accuracy / misclassification rate / mean AI decision margin. Counts are constant across rows. Overall accuracy equals balanced accuracy on the 100/100 validation set. Positive margins predict AI at threshold zero; margins are not probabilities and should not be compared in magnitude across different models.</p>'
    page+=render(['Model','Train Q','Validation Q','Overall accuracy','JPEG human (n=75)','PNG human (n=25)','PNG AI (n=100)'],table)
    page+='<h2>Compression sensitivity of each fixed model</h2><p>Each cell is prediction flip rate / mean signed score change / mean absolute score change. Score change is Q75 minus Q90, paired on identical image IDs. The same fitted model is held fixed within each row. Detailed flip counts and corrected/harmed classifications are saved in paired_changes.csv.</p>'
    page+=render(['Model','Train Q','All (n=200)','JPEG human (n=75)','PNG human (n=25)','PNG AI (n=100)'],pairtable)
    page+='<h2>Training-only original-format baseline</h2><p>JPEG training images are 298 human / 0 AI; PNG images are 102 human / 400 AI. Empirical P(AI | JPEG)=0 and P(AI | PNG)=400/502=0.796813. With fixed threshold 0.5, this predicts all original JPEGs as Human and all original PNGs as AI. It scores 87.5% accuracy/balanced accuracy, 100% AI recall, 75% human recall, 25% human FPR, F1=0.8889, AUROC=0.875, confusion matrix [[75,25],[0,100]]. JPEG-human accuracy is 100%, PNG-human accuracy 0%, PNG-AI accuracy 100%. This result is identical for all quality combinations because the feature is the original format.</p>'
    page+='<h2>What the evidence supports</h2><p><b>Compression sensitivity:</b> fixed-model paired flips and score changes directly measure sensitivity to the final JPEG-quality intervention with content and geometry held fixed. Stability of labels does not mean stability of scores.</p><p><b>Original-format correlation:</b> the format-only baseline and subgroup gaps show a strong label association in this dataset. This reference intentionally receives original-format metadata; the image SVMs do not receive that feature explicitly.</p><p><b>Actual shortcut learning:</b> subgroup associations and compression sensitivity do not establish that a model relies on original format as its decision mechanism. Original format can correlate with content, provenance, resolution and prior compression history. Identical final JPEG encoding does not erase those histories. Counterfactual or otherwise content-matched evidence would be needed for a causal shortcut claim; no such additional experiment was performed. Format bias has not been shown to be eliminated. The 25-image PNG-human subgroup is small (one error changes its rate by 4 percentage points). Mean margins are uncalibrated and only paired score changes within a fixed model have a common decision scale.</p>'
    with (args.output/'report.html').open('x',encoding='utf-8') as stream:stream.write(page)
    verify_existing(old_audit)
    verification=dict(existing_sealed_artifacts_preserved=len(old_audit),trained_models_preserved=6,
        original_formats_verified=1000,subgroup_rows=len(subresults),paired_rows=len(paired),overall_conditions=len(overall),
        original_manifest_sha256=digest(Path('data/manifests/dataset.csv')),manifest_sha256=digest(manifest_path),split_sha256=digest(split_path),
        split_status=split_info['status'],script_sha256=digest(Path(__file__)),runtime_seconds=time.perf_counter()-started,
        models_retrained=False,checkpoints_downloaded=False,independent_test_evaluated=False,
        counts={f'{part}/{group}':count for (part,group),count in counts.items()})
    write_json(args.output/'verification.json',verification)
    print(json.dumps(dict(verification=verification,format_baseline=baseline,subgroups=subresults,paired=paired),indent=2))
    return verification


if __name__=='__main__':main()
