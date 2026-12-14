import { useEffect, useState } from 'react';
import { useI18n } from '../../i18n';

const presets = [0, 1, 10, 50, 100];

export function CaptureInterval({value, change, live=false, disabled=false}: {
  value:number; change:(n:number)=>void; live?:boolean; disabled?:boolean;
}) {
  const {t} = useI18n();
  const options = presets.includes(value) ? presets : [...presets, value];
  const hint = t(value === 0 ? 'atlas.offHelp' : value === 1 ? 'atlas.eachHelp' :
    value < 50 ? 'atlas.normalHelp' : 'atlas.rareHelp');
  return <div className="atlas-interval">
    <select aria-label={t('atlas.interval')} title={hint} disabled={disabled}
      className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2 py-2 text-xs text-slate-100"
      value={value} onChange={e=>change(Number(e.target.value))}>
      {options.map(n=><option key={n} value={n}>{n===0 ? t('atlas.off') :
        n===1 ? t('atlas.each') : t('atlas.every',{n})}</option>)}
    </select>
    {live ? <details><summary>{t('atlas.impact')}</summary><p>{hint} {t('atlas.resourceHelp')} {t('atlas.liveHelp')}</p></details> :
      <p className="mt-1 text-[11px] leading-relaxed text-slate-400">{hint} {t('atlas.resourceHelp')}</p>}
  </div>;
}

export function LiveSampling({run,started,step}:{run:string;started:boolean;step?:number}) {
  const {t}=useI18n();
  const [value,setValue]=useState<number>();
  const [saving,setSaving]=useState(false);
  const [error,setError]=useState(false);
  const url='/api/runs/'+encodeURIComponent(run)+'/atlas/sampling';
  useEffect(()=>{
    if(saving)return;
    const controller=new AbortController();
    fetch(url,{signal:controller.signal}).then(async r=>r.ok ? r.json() : null).then(data=>{
      if(!controller.signal.aborted && Number.isInteger(data?.interval))setValue(data.interval);
    }).catch(()=>{});
    return ()=>controller.abort();
  },[url,started,saving,step!==undefined]);
  async function save(interval:number){
    setSaving(true);
    setError(false);
    try {
      const r=await fetch(url,{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({interval})});
      if(!r.ok)throw Error();
      setValue((await r.json()).interval);
    } catch {setError(true);}
    finally {setSaving(false);}
  }
  if(value===undefined)return null;
  return <div className="atlas-live">
    <CaptureInterval value={value} change={save} live disabled={saving}/>
    {error && <span role="alert">{t('atlas.saveError')}</span>}
  </div>;
}

export function CaptureCost({cost,step}:{cost:Record<string,number>;step:number}){
  const {t}=useI18n();
  return <details className="mb-4 text-xs text-slate-300">
    <summary className="cursor-pointer text-cyan-300">{t('atlas.impact')} · {t('atlas.step')} {step}</summary>
    {(['ms','rss_mib','cuda_mib'] as const).map(key=>{
      const delta=cost['delta_'+key];
      return cost[key]===undefined ? null : <p key={key}>{key==='ms'?t('atlas.step'):key==='rss_mib'?'RAM':'VRAM'} {cost[key].toFixed(2)}
        {delta!==undefined && ' (Δ '+(delta>0?'+':'')+delta.toFixed(2)+')'} {key==='ms'?'ms':'MiB'}</p>;
    })}
    <p>{t('atlas.comparison')}</p>
  </details>;
}
