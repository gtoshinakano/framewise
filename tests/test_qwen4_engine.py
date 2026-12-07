import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import local_text_runtime, visual_models


class Qwen4Test(unittest.TestCase):
    def test_availability_requires_every_shard_and_projector(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'
            projector = root / 'mmproj-BF16.gguf'
            server = root / 'llama-server'
            with patch.dict('os.environ', {'QWEN4_MODEL_PATH': str(model), 'QWEN4_PROJECTOR_PATH': str(projector), 'QWEN4_SERVER_PATH': str(server)}):
                model.touch()
                self.assertFalse(local_text_runtime.variant_status('qwen4')['available'])
                model.with_name(model.name.replace('00001-of-00002', '00002-of-00002')).touch()
                self.assertFalse(local_text_runtime.variant_status('qwen4')['available'])
                projector.touch()
                server.touch()
                self.assertTrue(local_text_runtime.variant_status('qwen4')['available'])
                self.assertTrue(visual_models.status('qwen4-35b')['available'])

    def test_qwen4_thinking_switch(self):
        with patch.object(local_text_runtime, 'selected_variant', return_value='qwen4'):
            self.assertEqual(local_text_runtime.thinking_kwargs(False)['reasoning_effort'], 'off')
            self.assertEqual(local_text_runtime.thinking_kwargs(True)['reasoning_effort'], 'high')

    def test_variant_args_carry_the_proven_fit_flags(self):
        env = dict(os.environ)
        env.pop('QWEN4_ARGS', None)
        with patch.dict('os.environ', env, clear=True):
            args = local_text_runtime.variant_args('qwen4')
        pairs = list(zip(args, args[1:]))
        for pair in (('--fit', 'on'), ('--n-gpu-layers', 'auto'), ('--lazy-mode', 'on'), ('--moe-cache-mib', '2048'),
                     ('-ctk', 'q8_0'), ('--spec-type', 'draft-mtp'), ('--temp', '1.0')):
            self.assertIn(pair, pairs)

    def test_qwen4_args_replace_the_defaults(self):
        with patch.dict('os.environ', {'QWEN4_ARGS': '--n-gpu-layers 4'}):
            self.assertEqual(local_text_runtime.variant_args('qwen4'), ['--n-gpu-layers', '4'])
