import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from experiments.diagnose_jpeg_formats import format_only, group_summary, paired_summary, write_csv
from experiments.evaluate_jpeg_independent import complete_test_manifest, main
from experiments.jpeg_quality import digest


class FormatDiagnosticTests(unittest.TestCase):
    def test_actual_format_and_training_only_frequencies(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'misleading.jpg'
            Image.new('RGB',(3,3)).save(path,format='PNG')
            with Image.open(path) as image:actual=image.format
            self.assertEqual(actual,'PNG')
            train=[dict(format='JPEG',label=0,category='real'),dict(format='PNG',label=0,category='real'),
                   *[dict(format='PNG',label=1,category='text2image') for _ in range(3)]]
            validation=[dict(format='JPEG',label=0,category='real'),dict(format=actual,label=0,category='real'),dict(format='PNG',label=1,category='text2image')]
            baseline,scores,predictions=format_only(train,validation)
            self.assertEqual(baseline['empirical_ai_frequency'],{'JPEG':0,'PNG':.75})
            np.testing.assert_array_equal(predictions,[0,1,1])
            changed=[dict(r,label=1) if i==1 else r for i,r in enumerate(validation)]
            np.testing.assert_array_equal(scores,format_only(train,changed)[1])

    def test_paired_changes_hold_model_fixed(self):
        rows=[dict(label=0),dict(label=1)]
        result=paired_summary(rows,np.array([-1.,.1]),np.array([.1,.2]))
        self.assertEqual(result['flip_count'],1)
        self.assertEqual(result['harmed_by_q75'],1)
        self.assertEqual(result['corrected_by_q75'],0)
        self.assertAlmostEqual(result['mean_signed_score_change'],.6)
        self.assertAlmostEqual(result['mean_absolute_score_change'],.6)

    def test_subgroup_errors_and_scores(self):
        result=group_summary([dict(label=0),dict(label=0)],np.array([-.2,.4]),np.array([0,1]))
        self.assertEqual(result['count'],2)
        self.assertEqual(result['misclassified_count'],1)
        self.assertEqual(result['accuracy'],.5)
        self.assertEqual(result['misclassification_rate'],.5)
        self.assertAlmostEqual(result['mean_ai_decision_score'],.1)

    def test_incomplete_test_refused_before_features(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);manifest=root/'test.csv'
            write_csv(manifest,[dict(sample_id=str(i),path=f'{i}.png',sha256='example',label=i%2) for i in range(71)])
            manifest.with_suffix('.json').write_text(json.dumps(dict(status='complete_verified_independent_test',
                completeness_reviewed=True,manifest_sha256=digest(manifest),expected_count=71)))
            with self.assertRaises(ValueError):complete_test_manifest(manifest,200,100)
            with patch('experiments.evaluate_jpeg_independent.cached_features') as extract:
                with self.assertRaises(ValueError):main(['--test-root',str(root),'--test-manifest',str(manifest),
                    '--expected-count','200','--expected-human','100','--output',str(root/'out'),'--execute'])
                extract.assert_not_called()
                self.assertFalse((root/'out').exists())

    def test_execution_requires_explicit_flag(self):
        with patch('experiments.evaluate_jpeg_independent.cached_features') as extract:
            with self.assertRaises(SystemExit):main(['--test-root','unused','--test-manifest','unused.csv',
                '--expected-count','200','--expected-human','100','--output','unused-output'])
            extract.assert_not_called()
