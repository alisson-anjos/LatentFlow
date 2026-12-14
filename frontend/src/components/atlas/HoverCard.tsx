import { useI18n } from '../../i18n';
import type { ModuleRow } from './graph';

export interface Hit { index:number; child?:number; x:number; y:number }

export function HoverCard({hit,row,color,total,gradient}:{
  hit:Hit; row:ModuleRow; color:string; total:number; gradient?:number;
}) {
  const {t}=useI18n();
  const left=hit.x>50;
  return <div className={'atlas-hit '+(left?'to-left':'')} style={{
    left:hit.x+'%',top:hit.y+'%',color
  }}>
    <div role="tooltip" className="atlas-tooltip">
      <div className="flex items-center justify-between gap-3">
        <b>{hit.index+1} / {total}</b>
        <span>{row.total.toLocaleString()} {t('atlas.total')}</span>
      </div>
      <strong>{row.kind}</strong>
      <code>{row.path}</code>
      <div className="atlas-ratio"><i style={{width:100*row.trainable/Math.max(1,row.total)+'%'}}/></div>
      <div>{t('atlas.trainable')} · {row.trainable.toLocaleString()}</div>
      {gradient!==undefined && <div>{t('atlas.gradient')} · {gradient.toPrecision(5)}</div>}
      {row.tensors.slice(0,2).map(item=><div key={item.name}>{item.name} [{item.shape.join(' × ')}] · {item.dtype}</div>)}
    </div>
  </div>;
}
