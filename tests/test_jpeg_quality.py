import tempfile
import json
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from PIL import Image

from clip_baseline.audit import training_weights
from clip_baseline.images import image_views, jpeg_roundtrip, letterbox, preprocessing_config, preprocessing_key
from experiments.jpeg_quality import main, paired_metrics, feature_identity, cached_features, require_verified_experimental_split, digest


class QualityTests(unittest.TestCase):
    def test_experimental_gate_checks_pixels_and_preserves_official_policy(self):
        import csv
        from artwork_classifier_refactor.artwork_classifier.data.partition import require_official_split
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            rows=[dict(sample_id=str(i),sha256=f'bytes{i}',source_id=f'source{i}') for i in range(2)]
            assignments=[dict(sample_id=str(i),split=part) for i,part in enumerate(('train','validation'))]
            audit=[dict(**row,decoded_rgb_sha256=f'pixels{i}') for i,row in enumerate(rows)]
            def write(name,records):
                with (root/name).open('w',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
            write('manifest.csv',rows);write('split.csv',assignments);write('audit.csv',audit)
            info=dict(status='verified_experimental',purpose='independent_controlled_jpeg_quality',provenance_confirmed=True,seed=42,
                      manifest_sha256=digest(root/'manifest.csv'),split_sha256=digest(root/'split.csv'),image_verification_file='audit.csv',image_verification_sha256=digest(root/'audit.csv'))
            (root/'split.json').write_text(json.dumps(info))
            require_verified_experimental_split(root/'manifest.csv',root/'split.csv')
            with self.assertRaises(ValueError):require_official_split(root/'manifest.csv',root/'split.csv')
            audit[1]['decoded_rgb_sha256']=audit[0]['decoded_rgb_sha256'];write('audit.csv',audit)
            with self.assertRaises(ValueError):require_verified_experimental_split(root/'manifest.csv',root/'split.csv')
            info['image_verification_sha256']=digest(root/'audit.csv');(root/'split.json').write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError,'leakage'):require_verified_experimental_split(root/'manifest.csv',root/'split.csv')

    def test_seeded_group_split_hits_exact_category_counts(self):
        from experiments.build_jpeg_split import exact_group_assignments
        rows=[]
        for label,category in ((0,'real'),(1,'text2image')):
            for i in range(500):
                source=f'pair{i}' if i<42 else f'{category}{i}'
                rows.append(dict(sample_id=f'{category}{i}',source_id=source,group_id=source,sha256=f'{category}{i}',label=str(label),category=category))
        audit=[dict(decoded_rgb_sha256=f'pixel{i}') for i in range(1000)]
        assignments,_=exact_group_assignments(rows,audit)
        self.assertEqual(assignments,exact_group_assignments(rows,audit)[0])
        for category in ('real','text2image'):
            self.assertEqual(sum(a['split']=='validation' and r['category']==category for r,a in zip(rows,assignments)),100)
        train={r['source_id'] for r,a in zip(rows,assignments) if a['split']=='train'}
        val={r['source_id'] for r,a in zip(rows,assignments) if a['split']=='validation'}
        self.assertFalse(train&val)

    def test_default_exact_and_only_quality_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'synthetic.png'
            pixels = np.random.default_rng(42).integers(0,256,(51,79,3),dtype=np.uint8)
            Image.fromarray(pixels).save(path)
            before = path.read_bytes()
            q90=image_views(path, ('canonical',))['canonical']
            q75=image_views(path, ('canonical',), jpeg_quality=75)['canonical']
            with Image.open(path) as source:
                for actual, quality in ((q90,90),(q75,75)):
                    np.testing.assert_array_equal(actual,jpeg_roundtrip(letterbox(source),quality,subsampling=0))
            self.assertEqual(q90.size,q75.size)
            self.assertFalse(np.array_equal(q90,q75))
            self.assertEqual(before,path.read_bytes())
            self.assertEqual(set(p.name for p in Path(folder).iterdir()),{'synthetic.png'})
        c90,c75=preprocessing_config(),preprocessing_config(75)
        for key in c90.keys()-{'view_jpeg_quality','jpeg_history'}:
            self.assertEqual(c90[key],c75[key])
        self.assertNotEqual(preprocessing_key(),preprocessing_key(75))
        self.assertEqual(c90['view_jpeg_quality']['canonical'],90)
        with self.assertRaises(ValueError):preprocessing_config(0)

    def test_two_category_weights_and_reject_bad_category(self):
        rows=[dict(category=c,width=100,height=100,format='PNG') for c in ('real','real','text2image','text2image')]
        weights,meta=training_weights(rows,None)
        np.testing.assert_allclose(weights,1)
        self.assertEqual(meta['category_shares'],{'real':.5,'text2image':.5})
        with self.assertRaises(ValueError):training_weights(rows[:2],None)

    def test_metrics_and_cache_separation(self):
        rows=[dict(sample_id=str(i),path=str(i),sha256=str(i),label=i%2,category=('real' if i%2==0 else 'text2image')) for i in range(4)]
        metrics=paired_metrics(rows,np.array([-1,1,-1,1]),np.array([1,1,-1,-1]))
        self.assertEqual(metrics['prediction_flip_rate'],.5)
        self.assertEqual(metrics['q90']['human_recall'],1)
        self.assertEqual(metrics['q75']['confusion_matrix'],[[1,1],[1,1]])
        a=feature_identity(rows,'pixel_baseline',90)[0]
        self.assertEqual(a,feature_identity(rows,'pixel_rbf',90)[0])
        self.assertNotEqual(a,feature_identity(rows,'pixel_baseline',75)[0])
        self.assertNotEqual(a,feature_identity(list(reversed(rows)),'pixel_baseline',90)[0])

    def test_missing_or_unverified_split_blocks_before_features(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            argv=['--root',str(root),'--manifest',str(root/'missing.csv'),'--split',str(root/'split.csv'),'--output',str(root/'out')]
            with patch('experiments.jpeg_quality.collect_views') as extract:
                with self.assertRaises(SystemExit):main(argv)
                with self.assertRaises(ValueError):main(argv+['--execute'])
                (root/'split.json').write_text(json.dumps({'status':'experimental','provenance_confirmed':True}))
                with self.assertRaises(ValueError):main(argv+['--execute'])
                extract.assert_not_called()
                self.assertFalse((root/'out').exists())

    def test_cache_round_trip_reuse_and_corruption_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            args=SimpleNamespace(cache=root/'cache',resnet_cache=root/'torch',device='cpu',batch_size=1)
            rows=[dict(sample_id='one',path='one.png',sha256='example')]
            values=np.ones((1,12),dtype=np.float32)
            with patch('experiments.jpeg_quality.collect_views',return_value=({'canonical':values},{})) as extract:
                cached_features(rows,root,'pixel_baseline',90,args,'train')
                np.testing.assert_array_equal(cached_features(rows,root,'pixel_rbf',90,args,'train'),values)
                self.assertEqual(extract.call_count,1)
                cached_features(rows,root,'pixel_rbf',75,args,'train')
                self.assertEqual(extract.call_count,2)
                path=next((root/'cache').rglob('features.npy'))
                quality=75 if 'jpeg_q75' in str(path) else 90
                path.write_bytes(b'corrupt')
                with self.assertRaises(ValueError):cached_features(rows,root,'pixel_rbf',quality,args,'train')
