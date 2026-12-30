# -*- coding: utf-8 -*-
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ahp_fuzzy
from config import INDICATORS


class EvaluationTests(unittest.TestCase):
    def test_ahp_weights_are_consistent(self):
        info = ahp_fuzzy.ahp_weights()
        self.assertEqual(set(info['weights']), set(INDICATORS))
        self.assertAlmostEqual(sum(info['weight_vector']), 1.0, places=3)
        self.assertTrue(info['consistent'])
        self.assertLess(info['cr'], 0.10)
        self.assertGreaterEqual(info['lambda_max'], 5.0)

    def test_ahp_rejects_wrong_matrix_shape(self):
        with self.assertRaises(ValueError):
            ahp_fuzzy.ahp_weights([[1.0, 2.0], [0.5, 1.0]])

    def test_fuzzy_evaluation_output_and_ordering(self):
        high = ahp_fuzzy.fuzzy_evaluate({k: 95.0 for k in INDICATORS})
        low = ahp_fuzzy.fuzzy_evaluate({k: 55.0 for k in INDICATORS})
        self.assertEqual(high['indicators'], INDICATORS)
        self.assertEqual(len(high['indicator_names_cn']), 5)
        self.assertAlmostEqual(sum(high['membership'].values()), 1.0, places=2)
        self.assertAlmostEqual(sum(high['weights'].values()), 1.0, places=2)
        self.assertGreater(high['comprehensive_score'], low['comprehensive_score'])
        self.assertIn(high['grade_level'], {'优秀', '良好', '合格', '待改进'})
        self.assertIsInstance(high['suggestions'], list)

    def test_evaluate_activity_fuses_optional_scores(self):
        raw = {'participation': 85, 'education': 85, 'innovation': 60,
               'influence': 80, 'sustainability': 85}
        merged = ahp_fuzzy.evaluate_activity(raw, sentiment_avg=0.9, ai_innovation_score=90)
        self.assertEqual(merged['scores']['innovation'], 72.0)
        self.assertEqual(merged['scores']['influence'], 82.4)
        self.assertEqual(merged['sentiment_avg'], 0.9)
        self.assertEqual(merged['ai_innovation_score'], 90.0)
        plain = ahp_fuzzy.evaluate_activity(raw)
        self.assertIsNone(plain['sentiment_avg'])
        self.assertIsNone(plain['ai_innovation_score'])
        self.assertEqual(plain['scores']['innovation'], 60.0)

    def test_suggestions_target_weakest_dimension(self):
        result = ahp_fuzzy.fuzzy_evaluate({'participation': 50, 'education': 95,
                                          'innovation': 95, 'influence': 95,
                                          'sustainability': 95})
        self.assertTrue(result['suggestions'])
        self.assertIn('参与度', result['suggestions'][0])
        self.assertLessEqual(len(result['suggestions']), 3)


if __name__ == '__main__':
    unittest.main()
