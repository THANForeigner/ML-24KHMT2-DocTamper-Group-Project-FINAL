"""Verify that the delivered notebook actually contains executable, self-contained source."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[1]


def test_notebook_cells_compile_and_snapshot_has_all_five_models_without_secrets():
    n=json.loads((ROOT/'notebooks/Group6_All5_Colab_AutoSave.ipynb').read_text())
    snapshot=None
    for i,cell in enumerate(n['cells']):
        if cell['cell_type']!='code':continue
        source=''.join(cell['source']);tree=ast.parse(source,filename=f'cell_{i}')
        if 'PROJECT_SNAPSHOT_BASE64 =' in source:snapshot=tree
    values={node.targets[0].id:ast.literal_eval(node.value) for node in snapshot.body
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name)
            and node.targets[0].id in ['PROJECT_SNAPSHOT_BASE64','EXPECTED_SNAPSHOT_SHA256']}
    packed=base64.b64decode(values['PROJECT_SNAPSHOT_BASE64'])
    assert hashlib.sha256(packed).hexdigest()==values['EXPECTED_SNAPSHOT_SHA256']
    with tarfile.open(fileobj=io.BytesIO(packed),mode='r:gz') as archive:
        names=archive.getnames()
        assert not any(name.endswith(('.pt','.pth','.pth.tar','.local.json')) for name in names)
        assert not any('auth.json' in name or 'token.json' in name for name in names)
        for model in ['dtd','swin_uper','catnet','mvss_net','pscc_net']:
            assert any(name.startswith('src/doctamper/models/'+model+'/') for name in names)
        for name in ['scripts/colab_a100_prepare.py','scripts/colab_a100_worker.py','scripts/colab_a100_queue.py','scripts/finalize_retraining_report.py']:
            ast.parse(archive.extractfile(name).read(),filename=name)


def test_parallel_notebook_assigns_three_cloud_models():
    n=json.loads((ROOT/'notebooks/Group6_Parallel_Colab3_AutoSave.ipynb').read_text())
    config=next(''.join(c['source']) for c in n['cells'] if c['cell_type']=='code' and 'MODELS =' in ''.join(c['source']))
    assert '"swin_uper,catnet,mvss_net"' in config
    assert 'AUTO_RELEASE_RUNTIME = False' in config
    for i,c in enumerate(n['cells']):
        if c['cell_type']=='code':ast.parse(''.join(c['source']),filename=f'cell_{i}')
