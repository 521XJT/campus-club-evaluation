# -*- coding: utf-8 -*-
import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app as app_module
import server_stdlib

SCORES = {'participation': 90, 'education': 86, 'innovation': 82,
          'influence': 80, 'sustainability': 78}


def _http_json(url, payload=None, method=None, timeout=10):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        headers['Content-Type'] = 'application/json'
    request = urllib.request.Request(
        url, data=data, headers=headers,
        method=method or ('POST' if data is not None else 'GET'))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode('utf-8')
            return (response.status,
                    {k.lower(): v for k, v in response.headers.items()},
                    json.loads(raw))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode('utf-8')
        return (exc.code,
                {k.lower(): v for k, v in exc.headers.items()},
                json.loads(raw))


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return int(sock.getsockname()[1])


class FastApiRegistrationTests(unittest.TestCase):
    def test_expected_routes_are_registered(self):
        expected = {
            '/health', '/api/algo/ahp/weights', '/api/algo/evaluate',
            '/api/algo/kmeans', '/api/algo/recommend', '/api/algo/apriori',
            '/api/algo/arima', '/api/algo/ga', '/api/algo/ga/pareto',
            '/api/algo/ga/insert', '/api/algo/nlp/feedback', '/api/algo/nlp/plan',
            '/api/algo/etl/run',
        }
        paths = {route.path for route in app_module.app.routes}
        self.assertTrue(expected <= paths, expected - paths)

    def test_health_and_evaluate_handlers(self):
        health = app_module.health()
        self.assertEqual(health['code'], 0)
        self.assertEqual(health['data']['status'], 'UP')
        evaluate = app_module.evaluate(app_module.EvaluateRequest(scores=SCORES))
        self.assertEqual(evaluate['code'], 0)
        data = evaluate['data']
        self.assertEqual(len(data['indicators']), 5)
        self.assertTrue(0 <= data['comprehensive_score'] <= 100)
        self.assertTrue(data['consistent'])


class StdlibHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class QuietHandler(server_stdlib.AlgoHandler):
            def log_message(self, fmt, *args):
                pass

        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), QuietHandler)
        cls.base = 'http://127.0.0.1:%d' % cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def test_health_weights_evaluate(self):
        status, headers, health = _http_json(self.base + '/health')
        self.assertEqual(status, 200)
        self.assertEqual(health['data']['status'], 'UP')
        self.assertEqual(health['data']['server'], 'stdlib')
        self.assertEqual(headers.get('access-control-allow-origin'), '*')
        status, headers, weights = _http_json(self.base + '/api/algo/ahp/weights')
        self.assertEqual(status, 200)
        self.assertTrue(weights['data']['consistent'])
        status, headers, evaluated = _http_json(
            self.base + '/api/algo/evaluate', {'scores': SCORES})
        self.assertEqual(status, 200)
        self.assertEqual(evaluated['code'], 0)
        self.assertAlmostEqual(sum(evaluated['data']['weights'].values()), 1.0, places=3)

    def test_arima_explicit_order_and_errors(self):
        status, headers, result = _http_json(
            self.base + '/api/algo/arima',
            {'series': [10, 12, 13, 15, 16, 18, 19, 21, 23, 24, 26, 27],
             'periods': 2, 'order': [1, 1, 1]})
        self.assertEqual(status, 200)
        self.assertEqual(result['code'], 0)
        self.assertEqual(len(result['data']['forecast']), 2)
        status, headers, missing = _http_json(self.base + '/api/does-not-exist')
        self.assertEqual(status, 404)
        self.assertEqual(missing['code'], 404)
        status, headers, options = _http_json(self.base + '/api/algo/evaluate', method='OPTIONS')
        self.assertEqual(status, 200)
        self.assertEqual(options['code'], 0)
        self.assertEqual(headers.get('access-control-allow-origin'), '*')


class FastApiHttpTests(unittest.TestCase):
    def test_uvicorn_http_smoke(self):
        port = _free_port()
        env = os.environ.copy()
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        env['PYTHONUTF8'] = '1'
        env['DEEPSEEK_API_KEY'] = ''
        proc = subprocess.Popen(
            [sys.executable, '-m', 'uvicorn', 'app:app', '--host', '127.0.0.1',
             '--port', str(port), '--log-level', 'warning'],
            cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        base = 'http://127.0.0.1:%d' % port
        try:
            deadline = time.time() + 25
            last_error = None
            started = False
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                try:
                    status, headers, health = _http_json(base + '/health', timeout=1)
                    if status == 200 and health.get('code') == 0:
                        started = True
                        break
                except Exception as exc:  # 服务尚未就绪
                    last_error = exc
                time.sleep(0.2)
            if not started:
                output = ''
                if proc.poll() is not None:
                    raw, _ = proc.communicate(timeout=3)
                    output = (raw or b'').decode('utf-8', 'replace')
                self.fail('uvicorn 未启动: %s; output=%s' % (last_error, output[-800:]))
            self.assertEqual(health['data']['status'], 'UP')
            self.assertFalse(health['data']['deepseek_key_configured'])
            status, headers, evaluated = _http_json(
                base + '/api/algo/evaluate', {'scores': SCORES})
            self.assertEqual(status, 200)
            self.assertEqual(evaluated['code'], 0)
            status, headers, missing = _http_json(base + '/api/does-not-exist')
            self.assertEqual(status, 404)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            if proc.stdout is not None:
                proc.stdout.close()


if __name__ == '__main__':
    unittest.main()
