import json
from pathlib import Path
import pytest
from size_full import estimate


def test_recorded_history_counts_and_scaling():
    history=json.loads(Path(__file__).with_name('history-20261217.json').read_text())
    result=estimate(history)
    assert result['searches']==474474 and len(result['rates'])==79
    assert 422e12 < result['retained_regions_bytes_estimate'] < 424e12
    for r in history['tasks']:
        if r['process']=='kmerseekSearch':r['realtime']='1h'
    changed=estimate(history)
    assert changed['search_task_hours_estimate'] != result['search_task_hours_estimate']
    history['tasks'][0]['status']='FAILED'
    with pytest.raises(AssertionError):estimate(history)
