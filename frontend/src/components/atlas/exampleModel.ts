import type { ModuleRow } from './graph';

// Illustrative metadata only. Never publish this fixture as session telemetry.
export function exampleModel(): ModuleRow[] {
  const rows = new Map<string,ModuleRow>();
  function add(path:string, kind:string, trainable=false) {
    const linear = kind === 'Linear';
    const total = linear ? 256 * 256 : 0;
    rows.set(path, {
      path, kind, total, trainable:trainable ? total : 0,
      stack:kind === 'ModuleList', gradient:null,
      tensors:linear ? [{name:'weight',shape:[256,256],dtype:'float32',device:'meta',trainable}] : [],
    });
  }
  add('', 'Transformer · 40L');
  add('embedding','Linear');
  add('blocks','ModuleList');
  for(let i=0;i<40;i++){
    const path='blocks.'+i;
    add(path,'TransformerBlock');
    add(path+'.input_norm','RMSNorm');
    add(path+'.attention','Attention');
    for(const key of ['query','key','value','out']) add(path+'.attention.'+key,'Linear',i%4!==0);
    add(path+'.post_norm','RMSNorm');
    add(path+'.mlp','MLP');
    for(const key of ['gate','up','down']) add(path+'.mlp.'+key,'Linear',i%4!==0);
  }
  add('output','Linear');
  const list = [...rows.values()];
  for(const row of list.slice(1).reverse()){
    const parent=rows.get(row.path.split('.').slice(0,-1).join('.'))!;
    parent.total+=row.total;
    parent.trainable+=row.trainable;
  }
  return list;
}
