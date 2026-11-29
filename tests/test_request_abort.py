"""A cancelled request to a plain-HTTP text server closes its connection, so llama-server drops that one generation."""
import http.server
import json
import select
import threading
import time
import unittest
import urllib.error
import urllib.request

from app import inference_worker


class Slow(http.server.BaseHTTPRequestHandler):
    closed = None
    reply = None

    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        if self.reply is not None:
            body = json.dumps(self.reply).encode()
            self.send_response(self.reply.get('status', 200))
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:  # a generation: answer only at the end, watching for the client leaving
            readable, _, _ = select.select([self.connection], [], [], 0.05)
            if readable and not self.connection.recv(1):
                type(self).closed.set()
                return

    def log_message(self, *args):
        pass


class RequestAbortTest(unittest.TestCase):
    def setUp(self):
        Slow.closed, Slow.reply = threading.Event(), None
        self.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Slow)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f'http://127.0.0.1:{self.server.server_port}/v1/chat/completions'

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def request(self):
        return urllib.request.Request(self.url, data=b'{}', headers={'Content-Type': 'application/json'}, method='POST')

    def test_cancelling_closes_the_connection(self):
        started = time.monotonic()

        def cancel_check():
            if time.monotonic() - started > 0.3:
                raise inference_worker.SummaryCancelled()

        with self.assertRaises(inference_worker.SummaryCancelled):
            inference_worker.request_json(self.request(), cancel_check, timeout=10)
        self.assertTrue(Slow.closed.wait(3), 'the server never saw the client leave')

    def test_answers_and_http_errors_are_read_like_urlopen(self):
        Slow.reply = {'choices': [{'message': {'content': 'ok'}}]}
        self.assertEqual(inference_worker.request_json(self.request(), lambda: None, timeout=5), Slow.reply)
        Slow.reply = {'status': 500, 'error': {'message': 'grammar'}}
        with self.assertRaises(urllib.error.HTTPError) as caught:
            inference_worker.request_json(self.request(), lambda: None, timeout=5)
        self.assertEqual((caught.exception.code, json.loads(caught.exception.read())['error']['message']), (500, 'grammar'))


if __name__ == '__main__':
    unittest.main()
