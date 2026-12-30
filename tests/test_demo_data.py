# -*- coding: utf-8 -*-
import re
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import generate_demo_data as generator

RAW_FILES = ('activity_raw.csv', 'student_raw.csv', 'feedback_raw.csv',
             'student_record_raw.csv', 'resource_usage.csv', 'monthly_resource.csv')


class SyntheticDataTests(unittest.TestCase):
    def test_generator_reproduces_committed_synthetic_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            generator.generate(Path(tmp))
            for name in RAW_FILES:
                self.assertEqual((Path(tmp) / name).read_bytes(), (ROOT / 'data' / name).read_bytes(), name)

    def test_synthetic_data_markers_and_referential_integrity(self):
        activities = pd.read_csv(ROOT / 'data' / 'activity_raw.csv')
        students = pd.read_csv(ROOT / 'data' / 'student_raw.csv', dtype=str)
        feedback = pd.read_csv(ROOT / 'data' / 'feedback_raw.csv')
        records = pd.read_csv(ROOT / 'data' / 'student_record_raw.csv')
        usage = pd.read_csv(ROOT / 'data' / 'resource_usage.csv')
        monthly = pd.read_csv(ROOT / 'data' / 'monthly_resource.csv')
        self.assertEqual(len(activities), 13)
        self.assertEqual(int(activities['activity_no'].duplicated().sum()), 1)
        self.assertTrue(activities['title'].str.contains('【合成】').all())
        self.assertEqual(len(students), 12)
        self.assertTrue(students['real_name'].str.startswith('合成学生').all())
        self.assertTrue(students['phone'].str.match(r'^130000000\d{2}$').all())
        self.assertTrue(students['student_no'].str.match(r'^20260000\d{2}$').all())
        self.assertTrue(set(feedback['activity_id']) <= set(activities['activity_id']))
        self.assertTrue(set(feedback['student_user_id']) <= set(students['student_user_id'].astype(int)))
        self.assertTrue(set(records['activity_id']) <= set(activities['activity_id']))
        self.assertTrue(set(records['student_user_id']) <= set(students['student_user_id'].astype(int)))
        self.assertTrue(feedback['content'].str.contains('【合成评价】').all())
        self.assertEqual(len(usage), 20)
        self.assertTrue(usage['resources'].fillna('').str.len().gt(0).all())
        self.assertEqual(len(monthly), 48)  # 24 个月 × 2 种资源
        self.assertEqual(monthly['month'].nunique(), 24)
        self.assertEqual(set(monthly['resource_name']), {'报告厅', '多媒体教室'})
        self.assertTrue((monthly['booking_count'] > 0).all())


if __name__ == '__main__':
    unittest.main()
