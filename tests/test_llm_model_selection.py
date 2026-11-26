"""Model selection must reach the backend without changing process settings."""

import ast
import json
import logging
import os
from pathlib import Path
import re
import typing
import unittest
from unittest.mock import Mock, patch

from ollama_backend import DEFAULT_MODEL, OllamaLLMEngine


class ModelSelectionTests(unittest.TestCase):
    def test_default_heavier_model_has_longer_timeout(self):
        with patch.dict(os.environ, {}, clear=True):
            engine = OllamaLLMEngine()
        self.assertEqual(engine.model_name, DEFAULT_MODEL)
        self.assertEqual(engine.model_name, 'qwen3.5:27b-q4_K_M')
        self.assertEqual(engine.timeout, 600)

    def test_explicit_timeout_is_respected(self):
        with patch.dict(os.environ, {'LLM_TIMEOUT': '240'}):
            engine = OllamaLLMEngine(model_name='qwen3.5:27b-q4_K_M')
        self.assertEqual(engine.timeout, 240)

    def test_explicit_selection_overrides_environment(self):
        with patch.dict(os.environ, {'LLM_MODEL': 'qwen3.5:9b'}):
            engine = OllamaLLMEngine(model_name='qwen3.5:27b-q4_K_M')
            self.assertEqual(engine.model_name, 'qwen3.5:27b-q4_K_M')
            self.assertEqual(os.environ['LLM_MODEL'], 'qwen3.5:9b')

    def test_environment_still_selects_model(self):
        with patch.dict(os.environ, {'LLM_MODEL': 'qwen3.5:4b'}):
            self.assertEqual(OllamaLLMEngine().model_name, 'qwen3.5:4b')

    def test_chat_sends_selected_model(self):
        engine = OllamaLLMEngine(model_name='qwen3.5:27b-q4_K_M')
        engine.loaded = True
        engine._request = Mock(return_value={
            'done': True, 'done_reason': 'stop', 'message': {'content': 'Description.'},
        })
        self.assertEqual(engine.generate('Source text'), 'Description.')
        payload = engine._request.call_args.args[2]
        self.assertEqual(payload['model'], 'qwen3.5:27b-q4_K_M')
        self.assertFalse(payload['think'])

    def test_report_analyzer_forwards_selection(self):
        # Execute the production constructor without loading models or a database.
        source = ast.parse(Path('unified_analyzer_re.py').read_text(encoding='utf-8-sig'))
        classes = [n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'ReportAnalyzer']
        namespace = dict(vars(typing))
        namespace.update(
            os=os, json=json, re=re, logger=logging.getLogger(__name__),
            Database=Mock(), RAGSystem=Mock(return_value=Mock(records=[])),
            CitationSelector=Mock(), DivisionExtractor=Mock(),
            DescriptionGenerator=Mock(), OllamaLLMEngine=OllamaLLMEngine,
            LLMEngine=OllamaLLMEngine,
        )
        exec(compile(ast.Module(body=classes, type_ignores=[]), 'analyzer', 'exec'), namespace)
        with patch.dict(os.environ, {'LLM_PROVIDER': 'ollama'}):
            analyzer = namespace['ReportAnalyzer'](llm_model='qwen3.5:27b-q4_K_M')
        self.assertEqual(analyzer.llm_engine.model_name, 'qwen3.5:27b-q4_K_M')
        namespace['DescriptionGenerator'].assert_called_once_with(analyzer.llm_engine)


if __name__ == '__main__':
    unittest.main()
