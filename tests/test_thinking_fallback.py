import contextlib
import json
import unittest
from unittest.mock import patch, Mock

from app import inference_worker, local_text_runtime


class ThinkingFallbackTest(unittest.TestCase):
    """Qwen4 can spend the whole token budget reasoning and answer with nothing (`finish_reason=length`);
    `chat_json` must then retry with thinking off instead of repeating the same request."""

    def ask(self, replies, thinking):
        requests = []
        model = Mock()
        model.ensure.return_value = 'http://127.0.0.1:1234'
        model.variant = 'qwen4'
        model.request.side_effect = lambda cancel_check=None: contextlib.nullcontext(('http://127.0.0.1:1234', 'qwen4'))
        def respond(req, *args, **kwargs):
            requests.append(json.loads(req.data))
            return replies.pop(0)
        usage = {}
        with patch.object(local_text_runtime, 'runtime', model), \
             patch.object(local_text_runtime, 'selected_variant', return_value='qwen4'), \
             patch.object(inference_worker, 'request_json', side_effect=respond):
            output, _model = inference_worker.chat_json('', 'system', {'e': 1}, (), provider='local',
                                                        thinking=thinking, usage_out=usage, validator=lambda o: o)
        return output, requests, usage

    def test_empty_length_answer_with_thinking_retries_without_thinking(self):
        replies = [{'choices': [{'message': {'content': ''}, 'finish_reason': 'length'}], 'usage': {}},
                   {'choices': [{'message': {'content': '{"a": "x"}'}, 'finish_reason': 'stop'}], 'usage': {}}]
        output, requests, usage = self.ask(replies, thinking=True)
        self.assertEqual(output, {'a': 'x'})
        self.assertTrue(requests[0]['chat_template_kwargs']['enable_thinking'])
        self.assertFalse(requests[1]['chat_template_kwargs']['enable_thinking'])
        self.assertTrue(usage['thinking_fallback'])

    def test_empty_length_answer_without_thinking_keeps_the_settings(self):
        replies = [{'choices': [{'message': {'content': ''}, 'finish_reason': 'length'}], 'usage': {}},
                   {'choices': [{'message': {'content': '{"a": "x"}'}, 'finish_reason': 'stop'}], 'usage': {}}]
        output, requests, usage = self.ask(replies, thinking=False)
        self.assertEqual(output, {'a': 'x'})
        self.assertFalse(requests[0]['chat_template_kwargs']['enable_thinking'])
        self.assertFalse(requests[1]['chat_template_kwargs']['enable_thinking'])
        self.assertNotIn('thinking_fallback', usage)

    def test_truncated_json_with_thinking_keeps_thinking(self):
        replies = [{'choices': [{'message': {'content': '{"a": '}, 'finish_reason': 'length'}], 'usage': {}},
                   {'choices': [{'message': {'content': '{"a": "x"}'}, 'finish_reason': 'stop'}], 'usage': {}}]
        output, requests, usage = self.ask(replies, thinking=True)
        self.assertEqual(output, {'a': 'x'})
        self.assertTrue(requests[0]['chat_template_kwargs']['enable_thinking'])
        self.assertTrue(requests[1]['chat_template_kwargs']['enable_thinking'])


if __name__ == '__main__':
    unittest.main()