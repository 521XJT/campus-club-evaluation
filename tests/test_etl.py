# -*- coding: utf-8 -*-
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import etl_pipeline


class EtlTests(unittest.TestCase):
    def test_masking_and_text_cleaning(self):
        self.assertEqual(etl_pipeline.mask_name('张三'), '张*')
        self.assertTrue(etl_pipeline.mask_name('合成学生01').startswith('合'))
        self.assertNotEqual(etl_pipeline.mask_name('合成学生01'), '合成学生01')
        self.assertEqual(etl_pipeline.mask_phone('13000000001'), '130****0001')
        self.assertEqual(etl_pipeline.mask_student_no('2026000001'), '2026****01')
        cleaned = etl_pipeline.clean_text('<p>联系电话 13000000001，学号 2026000001</p>')
        self.assertEqual(cleaned, '联系电话 130****0001，学号 2026****')

    def test_pipeline_writes_masked_synthetic_outputs_to_given_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            summary = etl_pipeline.run_pipeline(output_dir=out)
            self.assertEqual(summary['raw_rows'], {'activity': 13, 'student': 12, 'feedback': 30, 'record': 54})
            self.assertEqual(summary['clean_rows'], {'activity': 12, 'student': 12, 'feedback': 30, 'record': 54})
            self.assertEqual(summary['warehouse_rows'], 12)
            names = ('activity_clean.csv', 'student_clean.csv', 'feedback_clean.csv',
                     'record_clean.csv', 'activity_warehouse.csv')
            for name in names:
                self.assertTrue((out / name).is_file(), name)
            students = pd.read_csv(out / 'student_clean.csv', dtype=str)
            self.assertTrue(students['real_name'].str.contains(r'\*').all())
            self.assertTrue(students['phone'].str.contains(r'\*').all())
            self.assertTrue(students['student_no'].str.contains(r'\*').all())
            self.assertNotIn('13000000001', ''.join(students['phone'].tolist()))
            activities = pd.read_csv(out / 'activity_clean.csv')
            self.assertNotIn('<p>', ' '.join(activities['description'].astype(str)))
            self.assertIn('130****0001', ' '.join(activities['description'].astype(str)))
            self.assertIn('2026****', ' '.join(activities['plan_text'].astype(str)))
            feedback = pd.read_csv(out / 'feedback_clean.csv')
            self.assertNotIn('13000000099', ' '.join(feedback['content'].astype(str)))
            self.assertIn('130****0099', ' '.join(feedback['content'].astype(str)))
            warehouse = pd.read_csv(out / 'activity_warehouse.csv')
            self.assertEqual(len(warehouse), 12)
            cols = ('feedback_count', 'avg_score', 'sentiment_avg', 'attendance_count',
                    'avg_duration', 'avg_satisfaction', 'attendance_rate')
            for column in cols:
                self.assertIn(column, warehouse.columns)
            self.assertTrue(warehouse['feedback_count'].notna().any())
            self.assertTrue(warehouse['attendance_rate'].notna().any())


if __name__ == '__main__':
    unittest.main()
