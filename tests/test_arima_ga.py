# -*- coding: utf-8 -*-
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import arima_forecast
import ga_resource


class ArimaAndGaTests(unittest.TestCase):
    def test_fixed_order_forecast_interval_and_backtest(self):
        series = [40 + (index % 12) * 2 + 0.5 * index for index in range(24)]
        labels = ['2024-%02d' % (index + 1) for index in range(24)]
        result = arima_forecast.forecast_series(series, periods=3, order=(1, 1, 1),
                                                backtest_steps=2, labels=labels)
        self.assertEqual(result['order'], [1, 1, 1])
        self.assertEqual(len(result['forecast']), 3)
        self.assertEqual(len(result['lower']), 3)
        self.assertEqual(len(result['upper']), 3)
        self.assertEqual(len(result['history']), 24)
        self.assertEqual(result['history_labels'], labels)
        self.assertEqual(result['forecast_labels'], ['T+1', 'T+2', 'T+3'])
        for lower, _, upper in zip(result['lower'], result['forecast'], result['upper']):
            self.assertLessEqual(lower, upper)
        self.assertTrue(math.isfinite(result['aic']))
        self.assertEqual(set(result['backtest_metrics']), {'mae', 'rmse', 'mape'})
        self.assertTrue(all(math.isfinite(value) for value in result['backtest_metrics'].values()))

    def test_short_series_is_rejected(self):
        with self.assertRaises(ValueError):
            arima_forecast.forecast_series([1.0] * 7, periods=2)
        short_check = arima_forecast.check_stationarity([1.0] * 7)
        self.assertIsNone(short_check['p_value'])


class GaTests(unittest.TestCase):
    ACTIVITIES = [
        {'id': 1, 'title': '合成活动A', 'expected_participants': 80, 'score': 90, 'budget': 1000, 'priority': 1.2},
        {'id': 2, 'title': '合成活动B', 'expected_participants': 40, 'score': 80, 'budget': 600, 'priority': 1.0},
        {'id': 3, 'title': '合成活动C', 'expected_participants': 60, 'score': 70, 'budget': 800, 'priority': 1.0},
    ]
    VENUES = [
        {'id': 11, 'name': '示例场地甲', 'capacity': 100},
        {'id': 12, 'name': '示例场地乙', 'capacity': 60},
    ]
    SLOTS = [
        {'id': 101, 'label': '示例时段一'},
        {'id': 102, 'label': '示例时段二'},
    ]
    KWARGS = dict(equip_total=4, fund_total=3000, weights=(0.5, 0.5),
                  population_size=10, generations=5, mutation_rate=0.15,
                  elite_size=2, seed=42)

    def test_ga_result_structure_and_seed_reproducibility(self):
        first = ga_resource.run_ga(self.ACTIVITIES, self.VENUES, self.SLOTS, **self.KWARGS)
        second = ga_resource.run_ga(self.ACTIVITIES, self.VENUES, self.SLOTS, **self.KWARGS)
        self.assertEqual(first['plan'], second['plan'])
        self.assertEqual(first['fitness'], second['fitness'])
        self.assertEqual(len(first['plan']), 3)
        self.assertEqual({row['activity_id'] for row in first['plan']}, {1, 2, 3})
        self.assertTrue({row['resource_id'] for row in first['plan']} <= {11, 12})
        self.assertTrue({row['slot_id'] for row in first['plan']} <= {101, 102})
        self.assertEqual(first['generations'], 5)
        self.assertGreater(len(first['fitness_history']), 0)
        self.assertLessEqual(len(first['fitness_history']), 5)
        for key in ('fitness', 'utilization_rate', 'activity_score', 'penalty', 'fund_used'):
            self.assertTrue(math.isfinite(first[key]), key)
        self.assertGreaterEqual(first['utilization_rate'], 0.0)
        self.assertLessEqual(first['utilization_rate'], 1.0)
        self.assertTrue(all(row['is_adjusted'] == 0 for row in first['plan']))
        self.assertTrue(all(row['resource_type'] == 'VENUE' for row in first['plan']))

    def test_pareto_solutions_sorted_and_weighted(self):
        solutions = ga_resource.pareto_solutions(
            self.ACTIVITIES, self.VENUES, self.SLOTS, equip_total=4, fund_total=3000,
            weight_options=((0.2, 0.8), (0.8, 0.2)), population_size=8, generations=4, seed=5)
        self.assertEqual(len(solutions), 2)
        self.assertGreaterEqual(solutions[0]['fitness'], solutions[1]['fitness'])
        self.assertEqual([tuple(item['weights']) for item in solutions], [(0.8, 0.2), (0.2, 0.8)])
        self.assertTrue(all(len(item['plan']) == 3 for item in solutions))

    def test_insert_urgent_returns_marked_replan(self):
        urgent = {'id': 99, 'title': '紧急合成活动', 'expected_participants': 50,
                  'score': 95, 'budget': 500, 'priority': 2.0}
        result = ga_resource.insert_urgent_activity(
            self.ACTIVITIES, urgent, self.VENUES, self.SLOTS, equip_total=4, fund_total=3000,
            population_size=10, generations=4, seed=7)
        self.assertEqual(result['inserted_activity_id'], 99)
        self.assertEqual(len(result['plan']), 4)
        self.assertIn(99, {row['activity_id'] for row in result['plan']})
        self.assertTrue(all(row['is_adjusted'] == 1 for row in result['plan']))
        self.assertIsInstance(result['message'], str)
        self.assertIn('不保证', result['message'])


if __name__ == '__main__':
    unittest.main()
