import './replay.css';
import { useEffect, useMemo, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Download, Pause, Play, RotateCcw } from 'lucide-react';
import { useI18n } from '../../i18n';
import type { ModuleRow } from './graph';
import { downloadReplay, useReplay, type Frame, type Recording } from './replay';
import { Flight } from './Flight';

function ActivityGrid({rows,frames,id,frame,index,jump}:{rows:ModuleRow[];frames:Frame[];id:number;frame:Frame;index:number;jump:(f:Frame,n:number)=>void}){
  const {t}=useI18n();
  const [offset,setOffset]=useState(0);
  const [compare,toggle]=useState(false);
  const surface=useRef<HTMLDivElement>(null);
  const [tracking,follow]=useState(true);
  const byStep=compare && frames.length>1;
  const stride=Math.ceil(frame.order.length/48);
  const columns=useMemo(()=>byStep ? frames : Array.from({length:Math.ceil(frame.order.length/stride)},(_,i)=>({
    ...frame,order:frame.order.slice(i*stride,(i+1)*stride)
  })),[frame,frames,byStep,stride]);
  const data=useMemo(()=>columns.map(f=>{
    const counts=new Map<number,number>();
    for(const i of f.order)counts.set(i,(counts.get(i)??0)+1);
    return counts;
  }),[columns]);
  useEffect(()=>{
    const el=surface.current;
    if(!tracking || !el)return;
    const top=(id+1)*26;
    if(top<el.scrollTop+26 || top+26>el.scrollTop+el.clientHeight)
      el.scrollTop=Math.max(0,top-el.clientHeight/2);
    const col=byStep ? frames.indexOf(frame) : Math.floor(index/stride);
    const left=190+col*26;
    if(left<el.scrollLeft+190 || left+26>el.scrollLeft+el.clientWidth)
      el.scrollLeft=Math.max(0,left-(el.clientWidth+190)/2);
  },[id,frame,index,byStep,stride,frames,tracking]);
  const start=Math.floor(offset/26);
  return <>
    {frames.length>1 && <div className="flex gap-2">
      <button aria-pressed={!byStep} onClick={()=>toggle(false)}>{t('atlas.calls')}</button>
      <button aria-pressed={byStep} onClick={()=>toggle(true)}>{t('atlas.compare')}</button>
    </div>}
    <div ref={surface} className="activity-grid" onWheel={()=>follow(false)} onTouchStart={()=>follow(false)} onScroll={e=>setOffset(e.currentTarget.scrollTop)}>
    <div style={{minWidth:190+columns.length*26,height:(rows.length+1)*26}}>
      <div className="activity-axis"><strong>{t(byStep?'atlas.step':'atlas.calls')} →</strong>{columns.map((f,j)=><span key={j} title={String(byStep?f.step:j*stride+1)}>{byStep?f.step:j*stride+1}</span>)}</div>
      {rows.slice(start,start+50).map((row,i)=>{
        const key=start+i;
        return <div className="activity-row" key={key} style={{top:(key+1)*26}}>
          <strong title={row.path||row.kind}>{row.path||row.kind}</strong>
          {columns.map((f,j)=>{
            const n=data[j].get(key)??0;
            return <button key={j} disabled={!n} aria-pressed={key===id && (byStep ? frame.step===f.step : Math.floor(index/stride)===j)}
              title={(row.path||row.kind)+' · '+t('atlas.step')+' '+f.step+' · ×'+n}
              style={{background:n?'rgba(54,232,210,'+Math.min(.95,.36+Math.log2(n)*.18)+')':'#172436'}}
              onClick={()=>{follow(true);jump(byStep?f:frame,(byStep?0:j*stride)+f.order.indexOf(key));}}>{n||''}</button>;
          })}
        </div>;
      })}
    </div>
  </div></>;
}

interface Props { recording?:Recording; rows:ModuleRow[]; run?:string|null; step?:number; demo:boolean; grid:boolean; running?:boolean }
export default function Replay({recording,rows,run,step,demo,grid,running}:Props){
  const {t}=useI18n();
  const {frames:live,error,reload}=useReplay(demo||recording?undefined:run,step);
  const illustration=useMemo(()=>demo?[{step:0,order:rows.map((_,i)=>i).filter(i=>!rows[i].stack)}]:[],[rows,demo]);
  const frames:Frame[]=recording?.frames??(demo?illustration:live);
  const [held,hold]=useState<Frame>();
  useEffect(()=>{hold(undefined);play(false);move(0);track(true);},[recording]);
  const frame=(held && (frames.includes(held)||!recording) ? held:undefined)??frames[recording ? 0 : frames.length-1];
  const options=useMemo(()=>!frame || frames.includes(frame)?frames:[frame,...frames],[frames,frame]);
  const next=frame && options[options.indexOf(frame)+1];
  const following=useRef<Frame>();
  following.current=next;
  const [pos,move]=useState(0);
  const [speed,rate]=useState(1);
  const [playing,play]=useState(false);
  const list=useRef<HTMLDivElement>(null);
  const count=frame?.order.length??0;
  const index=Math.max(0,Math.min(pos,count-1));
  const [auto,track]=useState(true);
  function seek(n:number,f=frame){
    play(false);hold(f);move(n);track(true);
  }
  useEffect(()=>{
    if(!playing)return;
    const timer=setInterval(()=>{
      if(document.hidden)return;
      if(index+1<count)move(index+1);
      else if(following.current){
        hold(following.current);
        move(0);
      }else play(false);
    },600/speed);
    return ()=>clearInterval(timer);
  },[playing,grid,index,count,speed]);
  useEffect(()=>{
    if(auto && list.current)list.current.scrollTop=Math.max(0,index*51-list.current.clientHeight/2+26);
  },[index,auto,grid]);
  const [scroll,scrollTo]=useState(0);
  if(!frame)return <div className="m-auto max-w-md text-center">
    <p>{t(error?'atlas.saveError':step?'atlas.waitReplay':'atlas.needTrace')}</p>
    <button className="mx-auto mt-3" onClick={reload}>{t('atlas.retry')}</button>
  </div>;
  const order=frame.order,id=order[index],row=rows[id];
  const start=Math.max(0,Math.floor(scroll/51)-2);
  const peak=frame.grads?.reduce((a,b)=>Math.max(a,b),1e-12)??1;

  return <div className="atlas-replay">
    <div className="atlas-layout">
      <section className="atlas-stage replay-stage">
        <div className="flight-stats">
          <h1>{rows[0].kind}</h1>
          <div>{t('atlas.calls')} <b>{count}</b>　{t('atlas.modules')} <b>{rows.length}</b>
            {frame.loss!==undefined && <>　Loss <b>{frame.loss.toPrecision(5)}</b>　<b>{frame.ms?.toFixed(1)} ms</b>　VRAM <b>{frame.vram} MiB</b></>}
          </div>
          <p>{t(demo?'atlas.illustration':grid?'atlas.gridHelp':'atlas.orderHelp')} {frame.partial && t('atlas.incomplete')}</p>
        </div>
        {grid ? <ActivityGrid rows={rows} frames={options} id={id} frame={frame} index={index} jump={(f,n)=>seek(n,f)}/> :
        <>
          <div className="flight-cards">
            {[index-1,index,index+1,index+2].map(n=>{
              const r=rows[order[n]];
              return r ? <button key={n} aria-pressed={n===index} onClick={()=>seek(n)}>
                <span>#{n+1} · {r.kind}</span><b title={r.path}>{r.path||r.kind}</b>
              </button>:null;
            })}
          </div>
          <Flight order={order} rows={rows} position={index} seek={seek}/>
        </>}
      </section>
      <aside className="flight-aside">
        <div className="flex items-center justify-between gap-2"><strong>{t('atlas.activity')}</strong>
          <button title={t('atlas.export')} aria-label={t('atlas.export')} onClick={()=>downloadReplay(rows,options,demo)}><Download size={15}/></button>
        </div>
        <h2>{row.path||row.kind}</h2>
        <p>{row.kind} · {row.total.toLocaleString()} {t('atlas.total')}</p>
        {row.tensors.slice(0,2).map(w=><code key={w.name}>{w.name} [{w.shape.join(' × ')}] · {w.dtype}</code>)}
        {frame.grads?.length ? <div>
          <small>{t('atlas.gradient')}</small>
          <div className="flight-grads">{frame.grads.map((g,i)=><i key={i} title={'#'+i+' · '+g}
            style={{height:Math.max(2,100*g/peak)+'%',background:row.gradient===i?'#fff':undefined}}/>)}</div>
        </div>:null}
        <div className="flight-list" ref={list} onWheel={()=>track(false)} onTouchStart={()=>track(false)} onScroll={e=>scrollTo(e.currentTarget.scrollTop)}>
          <div style={{height:51*count,position:'relative'}}>
            {order.slice(start,start+34).map((m,i)=>{
              const r=rows[m],n=start+i;
              return <button key={n} style={{top:n*51}} aria-pressed={n===index} title={r.path} onClick={()=>seek(n)}>
                <small>#{n+1}</small><span>{r.path||r.kind}<small>{r.kind}</small></span>
              </button>;
            })}
          </div>
        </div>
      </aside>
    </div>
    <footer>
      {options.length>1 && <div className="flight-strip">
        {options.map(f=><button key={f.step} aria-pressed={f===frame} title={t('atlas.step')+' '+f.step}
          aria-label={t('atlas.step')+' '+f.step} onClick={()=>seek(0,f)}/>)}
      </div>}
      <div className="flight-controls">
        {!demo && <><label>{t('atlas.step')} <select value={frame.step} onChange={e=>seek(0,options.find(f=>f.step===+e.target.value))}>
          {options.map(f=><option key={f.step}>{f.step}</option>)}</select></label>
          {running && !recording && <button aria-pressed={!held} onClick={()=>{hold(undefined);play(false);move(0);track(true);}}>{t('atlas.live')}</button>}</>}
        <button aria-label={t('atlas.reset')} onClick={()=>seek(0,options[0])}><RotateCcw size={15}/></button>
        <button disabled={!index} aria-label={t('atlas.prev')} onClick={()=>seek(index-1)}><ChevronLeft size={16}/></button>
        <button className="flight-play" disabled={count<2 && options.length<2} onClick={()=>{
          hold(frame);track(true);
          if(!playing && index===count-1 && !next){hold(options[0]);move(0);}
          play(!playing);
        }}>{playing?<Pause size={15}/>:<Play size={15}/>} {t(playing?'atlas.pause':'atlas.playReplay')}</button>
        <button disabled={index===count-1} aria-label={t('atlas.next')} onClick={()=>seek(index+1)}><ChevronRight size={16}/></button>
        <input aria-label={t('atlas.calls')} type="range" min={0} max={count-1} value={index} onChange={e=>seek(Number(e.target.value))}/>
        <small>{index+1} / {count}</small>
        <select aria-label={t('atlas.speed')} value={speed} onChange={e=>rate(+e.target.value)}>
          {[.25,.5,1,2,4,8].map(n=><option key={n} value={n}>{n}×</option>)}
        </select>
      </div>
    </footer>
  </div>;

}
