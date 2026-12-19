import importlib.util
from pathlib import Path
from types import SimpleNamespace
import json
import pytest
import torch
from doctamper.training.retrain import dice, write_json

spec = importlib.util.spec_from_file_location('mvss_stable_eval', Path(__file__).resolve().parents[1]/'scripts/resume_mvss_stable_eval.py')
wrapper = importlib.util.module_from_spec(spec); spec.loader.exec_module(wrapper)

class Model(torch.nn.Module):
    def forward(self, x):
        return torch.zeros(len(x), 1, 2, 2), torch.zeros(len(x), 1, 4, 4)

def test_nonfinite_eval_retries_same_batch_and_records_provenance(tmp_path):
    def fail(*args):raise FloatingPointError('Nonfinite loss/probability for mvss_net')
    training = SimpleNamespace(forward_loss=fail, dice=dice, write_json=write_json, save_torch=lambda *args: None)
    fn = wrapper.install_eval_fallback(training, tmp_path)
    batch = {'image':torch.zeros(1,3,4,4), 'mask':torch.zeros(1,4,4), 'edge':torch.zeros(1,1,2,2), 'sample_key':['train/x']}
    loss, prob = fn(Model().eval(), batch, 'mvss_net')
    assert torch.isfinite(loss) and torch.isfinite(prob).all()
    assert json.loads((tmp_path/'numerical_fallbacks.jsonl').read_text())['sample_keys']==['train/x']
    with pytest.raises(FloatingPointError):fn(Model().train(), batch, 'mvss_net')
    with pytest.raises(FloatingPointError):fn(Model().eval(), batch, 'swin_uper')
