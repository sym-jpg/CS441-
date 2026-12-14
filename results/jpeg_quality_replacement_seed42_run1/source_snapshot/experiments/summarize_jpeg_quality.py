"""Recompute paired experiment reports from saved validation predictions; no fitting."""
import argparse
import csv
import hashlib
import html
import json
import shutil
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from experiments.jpeg_quality import FAMILIES, digest, paired_metrics, require_verified_experimental_split


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))


def dump(path,value):
    with path.open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    report=json.loads((args.run/'run.json').read_text())
    inputs=args.results/'inputs'
    split_info=require_verified_experimental_split(inputs/'dataset.csv',inputs/'split_seed42.csv')
    manifest=read(inputs/'dataset.csv');assignments=read(inputs/'split_seed42.csv')
    val_ids={r['sample_id'] for r in assignments if r['split']=='validation'}
    val_rows=[r for r in manifest if r['sample_id'] in val_ids]
    assert len(val_rows)==200 and Counter(r['label'] for r in val_rows)=={'0':100,'1':100}
    summary=[];comparisons={};runtimes=[];fits={};total_records=0
    for family in FAMILIES:
        predictions={}
        for quality in (90,75):
            folder=args.run/family/f'train_q{quality}'
            records=read(folder/'predictions.csv');total_records+=len(records)
            assert len(records)==400
            score={}
            for view in (90,75):
                selected=[r for r in records if int(r['quality'])==view]
                assert [r['sample_id'] for r in selected]==[r['sample_id'] for r in val_rows]
                assert [r['source_id'] for r in selected]==[r['source_id'] for r in val_rows]
                assert [int(r['label']) for r in selected]==[int(r['label']) for r in val_rows]
                score[view]=np.array([float(r['score']) for r in selected])
                assert np.isfinite(score[view]).all()
                assert np.array_equal(score[view]>=0,[int(r['prediction']) for r in selected])
            measured=paired_metrics(val_rows,score[90],score[75])
            saved=json.loads((folder/'metrics.json').read_text())
            for view in (90,75):
                assert measured[f'q{view}']==saved[f'q{view}']
                metric=saved[f'q{view}'];tn,fp=metric['confusion_matrix'][0];fn,tp=metric['confusion_matrix'][1]
                summary.append(dict(model=family,train_quality=quality,validation_quality=view,
                    **{key:metric[key] for key in ('accuracy','balanced_accuracy','ai_recall','human_recall','human_fpr','roc_auc','f1')},
                    tn=tn,fp=fp,fn=fn,tp=tp,compression_flip_rate=saved['prediction_flip_rate']))
            assert measured['prediction_flip_rate']==saved['prediction_flip_rate']
            predictions[quality]={view:score[view]>=0 for view in (90,75)}
            bundle=joblib.load(folder/'model.joblib');reducer=bundle['pipeline'].steps[0][1]
            samples=int(reducer.n_samples_ if hasattr(reducer,'n_samples_') else reducer.n_samples_seen_)
            assert samples==800
            fits[f'{family}/q{quality}']=dict(samples=samples,features=int(reducer.n_features_in_),
                components=int(reducer.n_components_) if hasattr(reducer,'n_components_') else None,
                kernel=bundle['pipeline']['svm'].kernel,C=bundle['pipeline']['svm'].C,gamma=bundle['pipeline']['svm'].gamma)
            runtimes.append(dict(model=family,train_quality=quality,**saved['runtime_seconds']))
            target=args.results/family/f'train_q{quality}';target.mkdir(parents=True,exist_ok=False)
            for name in ('metrics.json','predictions.csv'):shutil.copy2(folder/name,target/name)
        diagonal=predictions[90][90]!=predictions[75][75]
        comparisons[family]=dict(q90_fixed_model_compression_flip_rate=float(np.mean(predictions[90][90]!=predictions[90][75])),
            q75_fixed_model_compression_flip_rate=float(np.mean(predictions[75][90]!=predictions[75][75])),
            matched_retraining_prediction_flip_rate=float(diagonal.mean()),
            matched_balanced_accuracy_delta=report['models'][family]['train_q75']['q75']['balanced_accuracy']-report['models'][family]['train_q90']['q90']['balanced_accuracy'])
    assert total_records==2400
    for name,records in [('comparison.csv',summary),('runtime.csv',runtimes)]:
        with (args.results/name).open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    dump(args.results/'paired_comparisons.json',comparisons)
    dump(args.results/'fit_verification.json',fits)
    shutil.copy2(args.run/'run.json',args.results/'run.json')
    # Check all 1000 source images again after the run; the decoded-pixel audit is sealed to these byte hashes.
    for row in manifest:assert digest(args.root/row['path'])==row['sha256']
    before=json.loads(Path('outputs/dataset_review_20261211/preservation_before.json').read_text())
    changed=[]
    for rel,info in before.items():
        path=Path(rel)
        assert path.is_file(),rel
        if digest(path)!=info['sha256']:changed.append(rel)
    expected=['results/baseline_linear_seed42/artifact_audit.json','results/baseline_linear_seed42/model.metrics.json','results/baseline_linear_seed42/model.verification.json']
    assert sorted(changed)==expected
    for rel in expected:
        backup=Path('outputs/dataset_review_20261211/original_results')/Path(rel).relative_to('results')
        assert digest(backup)==before[rel]['sha256']
    reproduction=json.loads((args.results/'reproduction.json').read_text())
    for rel,sha in reproduction['source_sha256'].items():assert digest(Path(rel))==sha,rel
    checks=dict(validation_ids_identical_all_12_conditions=True,prediction_records=total_records,
        saved_metrics_recomputed_exactly=True,source_overlap=0,file_hash_overlap=0,decoded_rgb_overlap=0,
        experimental_split_status=split_info['status'],all_1000_image_hashes_unchanged=True,
        reducers_fit_on_800_training_images_only=True,preexisting_files_verified=len(before),
        previous_artifacts_unchanged_since_sync=True,independent_test_used=False,extra_tuning=False,
        source_snapshot_verified=True,total_runtime_seconds=report['runtime_seconds'])
    dump(args.results/'verification.json',checks)
    def pct(value):return f'{100*value:.2f}%'
    names={'pixel_baseline':'Pixel PCA100 + Linear SVM','pixel_rbf':'Pixel PCA50 + RBF SVM','resnet_rbf':'Frozen ResNet50 + RBF SVM'}
    table=''.join('<tr>'+''.join(f'<td>{html.escape(str(value))}</td>' for value in [names[r['model']],r['train_quality'],r['validation_quality'],pct(r['accuracy']),pct(r['balanced_accuracy']),pct(r['ai_recall']),pct(r['human_recall']),pct(r['human_fpr']),f"{r['roc_auc']:.4f}",f"{r['f1']:.4f}",f"[[{r['tn']}, {r['fp']}], [{r['fn']}, {r['tp']}]]",pct(r['compression_flip_rate'])])+'</tr>' for r in summary)
    runtime_table=''.join('<tr>'+''.join(f'<td>{v}</td>' for v in [names[r['model']],r['train_quality'],*[f'{r[k]:.3f}' for k in ('train_features','fit','validation_features_shared','scoring')]])+'</tr>' for r in runtimes)
    page=f'''<!doctype html><meta charset="utf-8"><title>Controlled Q90 / Q75 SVM experiment</title>
<style>body{{font:15px system-ui;max-width:1550px;margin:35px auto;padding:20px;color:#202124}}h1{{font-size:25px}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:9px;border-bottom:1px solid #ddd;text-align:right}}td:first-child,th:first-child{{text-align:left}}th{{background:#f2f3f4}}.scroll{{overflow:auto}}p{{max-width:1050px;line-height:1.6}}</style>
<h1>Independent controlled JPEG-quality experiment</h1><p>500 human + 500 text-to-image AniPrO images; seed 42; source-grouped 800/200 split with exact class balance. This is a verified experimental split, not the teammate's official split. Only in-memory JPEG quality changes: Q90 versus Q75, both 4:4:4; identical geometry and preprocessing. No tuning or independent test use.</p>
<h2>Validation results: all 12 conditions</h2><p>Confusion matrices: rows are true Human/AI; columns are predicted Human/AI. Compression flip rate compares Q90 and Q75 validation predictions for the same fixed fitted model; it is repeated on both condition rows.</p><div class="scroll"><table><tr>{''.join('<th>'+x+'</th>' for x in ['Model','Train Q','Validation Q','Accuracy','Balanced accuracy','AI recall','Human recall','Human FPR','AUROC','F1','Confusion matrix','Compression flips'])}</tr>{table}</table></div>
<h2>Runtime (seconds)</h2><p>Total runner wall time: {report['runtime_seconds']:.2f} seconds. Training-feature time includes extraction or cache loading; pixel RBF reuses the linear model's pixel cache. Validation feature extraction is shared across both fitted qualities and is listed twice for clarity; scoring covers both validation views. Do not sum shared columns twice.</p><table><tr>{''.join('<th>'+x+'</th>' for x in ['Model','Train Q','Train features','Fit','Shared validation features','Paired scoring'])}</tr>{runtime_table}</table>
<h2>Integrity and interpretation</h2><p>Zero cross-partition source, byte-hash or decoded-RGB overlap. All 1000 input hashes unchanged after training; all six PCA/scalers fitted on 800 training samples only. 2400 saved prediction rows reproduce the metrics exactly. All previous datasets/models/results are preserved. Upstream file/source mapping is verified for all images; full upstream content identity was previously checked only for a 15-image sample.</p><p>This is a single split, with no significance claim or model selection from independent testing. JPEG quality controls the final encoding stage, not prior compression history, generator effects, or content differences. These numbers use a different dataset/split from the original 48.5%/58%/71% baselines and are not a direct improvement comparison.</p>'''
    with (args.results/'report.html').open('x',encoding='utf-8') as stream:stream.write(page)
    print(json.dumps(dict(verification=checks,comparison=summary,runtime=runtimes,paired=comparisons),indent=2))


if __name__=='__main__':main()
