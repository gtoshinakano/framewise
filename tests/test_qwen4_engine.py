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
