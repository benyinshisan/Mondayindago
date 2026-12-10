"""Evidence-summary checks independent of training. 陈博文 2260031814."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

path=Path(__file__).parents[1]/'scripts/analyze_pong_feedback.py'
spec=importlib.util.spec_from_file_location('feedback_analysis',path)
analysis=importlib.util.module_from_spec(spec);spec.loader.exec_module(analysis)

def test_actual_sequences_merge_equivalent_macro_parameters():
    macros=[
        {'kind':'alternating','duration':4,'period':2,'direction':2},
        {'kind':'blocked','duration':4,'period':1,'direction':2},
        {'kind':'constant','duration':4,'period':1,'direction':2},
        {'kind':'base','duration':8,'period':1,'direction':2},
    ]
    result=analysis.selection_diversity([{'macro':m} for m in macros])
    assert result['distinct_sequences']==2
    assert result['interventions']==3 and result['abstentions']==1
    assert result['largest_sequence_fraction']==pytest.approx(2/3)
    assert result['sequence_entropy_bits']==pytest.approx(0.9182958340544896)

def test_crossed_interval_preserves_identical_paired_outcomes():
    assert analysis.interval(np.zeros((3,50)))==[0.,0.]
    assert analysis.interval(np.ones((3,50)))==[1.,1.]
