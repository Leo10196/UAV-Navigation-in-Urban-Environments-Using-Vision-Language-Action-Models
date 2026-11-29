import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
from uav_nav.openfly_prompt import format_prompt

class PromptTests(unittest.TestCase):
    def test_matches_pinned_training_builder(self):
        root=Path(__file__).resolve().parents[1]/'third_party/openfly_reference/c075075497a7122bad82f5b76b9be926ad5a81b3/train/model'
        def module(name, file):
            spec=importlib.util.spec_from_file_location(name,root/file)
            m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
        base=module('model.base_prompter','base_prompter.py')
        with patch.dict(sys.modules,{'model':types.ModuleType('model'),'model.base_prompter':base}):
            official=module('official_prompt','prompt_llama2.py')
        for instruction in ['Turn LEFT.', 'Stop here.', 'Fly past <image> the building']:
            builder=official.LLaMa2ChatPromptBuilder('prismatic')
            builder.add_turn('human',f'What action should the robot take to {instruction.lower()}?')
            self.assertEqual(format_prompt(instruction,'train_llama2'),builder.get_prompt())
    def test_legacy_preserved_and_invalid_rejected(self):
        self.assertEqual(format_prompt(' Turn LEFT. '),' Turn LEFT. ')
        for text,mode in [('', 'eval_raw'),('x','unknown')]:
            with self.assertRaises(ValueError):format_prompt(text,mode)
