import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
const read=f=>readFileSync(f,'utf8');
const source=['vendor/calculator-core.js','vendor/models.js','vendor/xlsx.js','weights.js','precision.js','tensors.js','engine.js','megatron.js','inference.js','rl.js','profiles.js','help.js','reports.js','ui.js'].map(read).join('\n;\n');
mkdirSync('dist', {recursive:true});
writeFileSync('dist/index.html',read('layout.html').replace('/*CSS*/',()=>read('style.css')).replace('/*JS*/',()=>source).replace('NOTICES',()=>read('vendor/LICENSE')+'\n'+read('vendor/THIRD_PARTY_NOTICES.md')));
