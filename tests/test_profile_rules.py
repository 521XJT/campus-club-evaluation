# -*- coding: utf-8 -*-
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import apriori_rules
import kmeans_profile


class ProfileAndRulesTests(unittest.TestCase):
    def test_build_features_and_cluster_on_synthetic_records(self):
        records = pd.read_csv(ROOT / 'data' / 'student_record_raw.csv')
        features = kmeans_profile.build_features(records)
        self.assertEqual(len(features), 12)
        for column in kmeans_profile.FEATURE_COLUMNS:
            self.assertIn(column, features.columns)
        self.assertTrue(features['preference_types'].apply(len).gt(0).all())
        clustered, diagnostics = kmeans_profile.cluster_students(features, k=3)
        self.assertEqual(len(clustered), 12)
        self.assertEqual(clustered['cluster_id'].nunique(), 3)
        self.assertEqual(diagnostics['final_k'], 3)
        self.assertGreaterEqual(diagnostics['recommended_k'], 2)
        self.assertTrue(clustered['cluster_label'].notna().all())
        self.assertEqual(len(clustered.iloc[0]['feature_vector']), 5)

    def test_recommendation_scoring_exclusion_and_order(self):
        profile = {'preference_types': ['学术讲座'], 'preferred_time_slots': ['晚间']}
        activities = pd.DataFrame([
            {'id': 1, 'title': '合成A', 'type': '学术讲座', 'actual_participants': 100,
             'start_time': '2025-11-06 19:00:00'},
            {'id': 2, 'title': '合成B', 'type': '文艺演出', 'actual_participants': 100,
             'start_time': '2025-11-06 09:00:00'},
            {'id': 3, 'title': '合成C', 'type': '学术讲座', 'actual_participants': 50,
             'start_time': '2025-11-07 14:00:00'},
        ])
        result = kmeans_profile.recommend_activities(profile, activities, top_n=5)
        self.assertEqual([row['activity_id'] for row in result], [1, 3, 2])
        self.assertAlmostEqual(result[0]['score'], 1.0, places=4)
        self.assertEqual(result[0]['reason'], '类型匹配')
        self.assertEqual(result[2]['reason'], '热门活动')
        excluded = kmeans_profile.recommend_activities(profile, activities, exclude_ids=[1])
        self.assertEqual([row['activity_id'] for row in excluded], [3, 2])
        limited = kmeans_profile.recommend_activities(profile, activities, top_n=1)
        self.assertEqual(len(limited), 1)

    def test_apriori_on_synthetic_resource_patterns(self):
        raw = pd.read_csv(ROOT / 'data' / 'resource_usage.csv')
        raw['resources'] = raw['resources'].apply(
            lambda value: [item.strip() for item in str(value).split(',') if item.strip()])
        transactions = apriori_rules.build_transactions(raw.to_dict(orient='records'))
        self.assertEqual(len(transactions), 20)
        result = apriori_rules.apriori(transactions, min_support=0.15,
                                       min_confidence=0.6, min_lift=1.0, max_len=3)
        self.assertEqual(result['transaction_count'], 20)
        self.assertTrue(result['frequent_itemsets'])
        self.assertTrue(result['rules'])
        single_items = {tuple(item['items']) for item in result['frequent_itemsets'] if len(item['items']) == 1}
        self.assertIn(('资源:经费',), single_items)
        for rule in result['rules']:
            self.assertGreaterEqual(rule['support'], 0.15)
            self.assertGreaterEqual(rule['confidence'], 0.6)
            self.assertGreaterEqual(rule['lift'], 1.0)
            self.assertIn('text', rule)
        explanations = apriori_rules.explain_rules(result['rules'], top_n=3)
        self.assertTrue(explanations)
        self.assertLessEqual(len(explanations), 3)
        self.assertTrue(all('支持度' in line for line in explanations))
        with self.assertRaises(ValueError):
            apriori_rules.apriori([])


if __name__ == '__main__':
    unittest.main()
