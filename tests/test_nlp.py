# -*- coding: utf-8 -*-
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import deepseek_client


class NlpClientTests(unittest.TestCase):
    def test_desensitize_masks_phone_and_student_number(self):
        masked = deepseek_client.desensitize('电话 13812345678，学号 2026123456')
        self.assertIn('138****5678', masked)
        self.assertIn('2026****', masked)
        self.assertNotIn('13812345678', masked)
        self.assertNotIn('2026123456', masked)
        self.assertEqual(deepseek_client.desensitize(''), '')

    def test_extract_json_handles_plain_fenced_and_prefixed_output(self):
        self.assertEqual(deepseek_client._extract_json('{"a": 1}'), {'a': 1})
        fenced = '```json\n{"b": 2}\n```'
        self.assertEqual(deepseek_client._extract_json(fenced), {'b': 2})
        prefixed = '分析结果如下：\n{"c": 3}\n以上仅供参考。'
        self.assertEqual(deepseek_client._extract_json(prefixed), {'c': 3})
        self.assertIsNone(deepseek_client._extract_json('无法解析的内容'))
        self.assertIsNone(deepseek_client._extract_json(''))

    def test_missing_key_returns_offline_failures_without_network(self):
        with mock.patch.object(deepseek_client, 'DEEPSEEK_API_KEY', ''):
            with mock.patch.object(deepseek_client.requests, 'post') as fake_post:
                chat = deepseek_client.chat([{'role': 'user', 'content': 'ping'}])
                feedback = deepseek_client.analyze_feedback_sentiment('学术讲座', 5, '合成评价')
                plan = deepseek_client.evaluate_plan_innovation('合成活动', '学术讲座', '合成方案')
        fake_post.assert_not_called()
        self.assertFalse(chat['success'])
        self.assertEqual(chat['error'], '未配置 DEEPSEEK_API_KEY')
        self.assertEqual(chat['content'], '')
        self.assertFalse(feedback['success'])
        self.assertEqual(feedback['raw'], '')
        self.assertFalse(plan['success'])
        self.assertEqual(plan['raw'], '')

    def test_feedback_parsing_clamps_values_and_masks_before_chat(self):
        fake_content = '```json\n' + json.dumps({'sentiment_score': 1.7, 'sentiment_label': 'positive',
                                                 'keywords': '清晰，实用', 'suggestion': '继续保持' },
                                                 ensure_ascii=False) + '\n```'
        fake_chat = mock.MagicMock(return_value={'success': True, 'content': fake_content,
                                                'usage': {'total_tokens': 18}, 'latency_ms': 12})
        with mock.patch.object(deepseek_client, 'chat', fake_chat):
            result = deepseek_client.analyze_feedback_sentiment('学术讲座', 5, '联系 13812345678，内容清晰')
        self.assertTrue(result['success'])
        self.assertEqual(result['sentiment_score'], 1.0)
        self.assertEqual(result['sentiment_label'], 'POSITIVE')
        self.assertEqual(result['keywords'], ['清晰，实用'])
        self.assertEqual(result['latency_ms'], 12)
        prompt = fake_chat.call_args.args[0][0]['content']
        self.assertIn('138****5678', prompt)
        self.assertNotIn('13812345678', prompt)


if __name__ == '__main__':
    unittest.main()
