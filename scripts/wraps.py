"""Generate the native FSDP module sizes for the hybrid decoder from the same headers as weights.js."""
import json, sys, re, math
from pathlib import Path
from collections import Counter, defaultdict
folder = Path(sys.argv[1])
units = defaultdict(Counter)
for name in sorted(set(json.loads((folder/'index').read_bytes())['weight_map'].values())):
    for key, header in json.loads((folder/(name+'.json')).read_bytes()).items():
        if key == '__metadata__' or '.experts.' in key or key.endswith(('.weight_scale','.weight_scale_inv','.scale')):
            continue
        dims = header['shape']
        k = re.match(r'language_model.model.layers\.(\d+)\.(self_attn|block_sparse_moe|mlp)\.',key)
        if k:
            layer, kind = k.groups()
            unit = ('attention' if kind == 'self_attn' else 'ffn')+layer
        elif key.startswith('vision_tower.encoder.blocks.'):
            unit='vision'+key.split('.')[3]
        elif key.startswith('mm_projector.'):unit='projector'
        elif key.startswith('vision_tower.'):unit='visionRoot'
        elif key.endswith('lm_head.weight'):unit='head'
        elif key.endswith('embed_tokens.weight'):unit='embedding'
        else:unit='root'
        units[unit][dims[0]]+=math.prod(dims[1:])
shapes=[]
def ref(unit):
    rows=sorted(units[unit].items())
    assert rows
    if rows not in shapes: shapes.append(rows)
    return shapes.index(rows)
out={key:ref(key) for key in ['root','visionRoot','head','embedding','projector']}
out.update({key:[ref(key+str(i)) for i in range(sum(k.startswith(key) and k[len(key):].isdigit() for k in units))] for key in ['attention','ffn','vision']})
out['shapes']=shapes
print('const hybridWraps='+json.dumps(out,separators=(',',':'))+';')
