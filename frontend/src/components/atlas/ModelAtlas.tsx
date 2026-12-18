import { CaptureCost, LiveSampling } from './Sampling';
import './atlas.css';
import { readRecording, type Recording } from './replay';
import { FolderOpen } from 'lucide-react';
import { useConnections, useTrace } from './trace';
import { HoverCard, type Hit } from './HoverCard';
import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Box, X, Pause, Play, RotateCcw, ChevronLeft, ChevronRight, Layers, Activity } from 'lucide-react';
import { useI18n } from '../../i18n';
import type { StepMetric } from '../../types/graph';
import { hierarchy, norm, palette, type ModuleRow } from './graph';

const Replay = lazy(()=>import('./Replay'));
const Scene = lazy(() => import('./Scene'));
const button = 'rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 hover:bg-slate-800';

type AtlasMode = 'model'|'flight'|'grid';
interface AtlasProps {
  initialMode?:AtlasMode;
  run?: string | null;
  metrics: StepMetric[];
  running?: boolean;
}

export function ModelAtlas({ run, metrics, running, initialMode }: AtlasProps) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  return <>
    <button type="button" className="flex items-center gap-1 text-xs text-cyan-300 hover:text-white"
      title={t('atlas.title')} aria-label={t('atlas.title')} onClick={e => {
        e.stopPropagation();
        setOpen(true);
      }}>
      <Box size={16} /><span className="hidden xl:inline">{t('atlas.title')}</span>
    </button>
    {open && createPortal(<Explorer initialMode={initialMode} run={run} running={running} metrics={metrics} close={() => setOpen(false)} />, document.body)}
  </>;
}

function Explorer({ run, metrics, running, close, initialMode }: AtlasProps & { close: () => void }) {
  const { t } = useI18n();
  const dialog = useRef<HTMLDialogElement>(null);
  const [rows, setRows] = useState<ModuleRow[]>();
  const [demo, setDemo] = useState(!run && !running);
  const started = metrics.length > 0;
  const [retry, refresh] = useState(0);
  const [trail, navigate] = useState<string[]>(['']);
  const [index, select] = useState(0);
  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    return () => el.close();
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    async function load() {
      if (demo) {
        const { exampleModel } = await import('./exampleModel');
        if (!signal.aborted) setRows(exampleModel());
        return;
      }
      if (!run) return;
      const response = await fetch('/api/runs/' + encodeURIComponent(run) + '/atlas', {signal});
      const data = response.ok ? await response.json() : [];
      if (!signal.aborted) setRows(Array.isArray(data) ? data : []);
    }
    void load().catch(() => { if (!signal.aborted) setRows([]); });
    return () => controller.abort();
  }, [run, retry, demo]);
  // A snapshot requested during loading may only become available by the first step.
  useEffect(() => {
    if (!demo && running && started && rows?.length === 0 && retry === 0) refresh(1);
  }, [demo, running, started, rows, retry]);
  const tree = useMemo(() => hierarchy(rows ?? []), [rows]);
  const parent = trail[trail.length - 1];
  const visible = useMemo(() => {
    const children = tree.get(parent);
    if (!children) return rows ?? [];
    // Show repeated blocks together on entry, including separate streams.
    return parent ? children : children.flatMap(row =>
      row.stack && !row.tensors.length ? tree.get(row.path) ?? [row] : [row]);
  }, [tree, parent, rows]);
  const facets=useMemo(()=>parent ? visible.flatMap(row=>tree.get(row.path)?.slice(0,16) ?? []) : [],[parent,visible,tree]);
  const [picked,pick]=useState<ModuleRow>();
  const current = picked ?? visible[index];
  const inspector = useRef<HTMLElement>(null);
  useEffect(()=>{ if(inspector.current) inspector.current.scrollTop=0; },[current?.path]);
  const inspectIndex=picked ? visible.length+facets.indexOf(picked) : index;
  function choose(i:number){pick(undefined);select(i);setHit(null);}
  function inspect(i:number,child:number){
    choose(i);
    setTour(false);
    pick(tree.get(visible[i].path)?.[child]);
  }
  const [hit, setHit] = useState<Hit | null>(null);
  const target = hit && visible[hit.index];
  const hovered = target && hit?.child !== undefined ? tree.get(target.path)?.[hit.child] : target;
  const [surroundings, setSurroundings] = useState<[number,number][]>([]);
  const context = surroundings[surroundings.length-1];
  const latest = demo ? undefined : metrics[metrics.length - 1];
  const trace=useTrace(demo ? undefined : run,latest?.atlas_step);
  useEffect(()=>{
    if (!demo && rows?.length===0 && latest?.atlas_step) refresh(n=>n+1);
  },[latest?.atlas_step, demo, rows?.length]);
  const connections=useConnections(trace,rows,visible,facets);
  const [showTrace,toggleTrace]=useState(true);
  const measured=showTrace && !!connections;
  const [playing, play] = useState(() => !matchMedia('(prefers-reduced-motion: reduce)').matches);
  const [tour, setTour] = useState(false);
  const [speed, setSpeed] = useState(1);
  useEffect(()=>{
    if (!tour || !visible.length) return;
    const timer = window.setInterval(()=>select(i=>(i+1)%visible.length),1500/speed);
    return ()=>window.clearInterval(timer);
  },[tour,speed,visible.length]);
  const [recording,loadRecording]=useState<Recording>();
  const [invalid,showError]=useState(false);
  const upload=useRef<HTMLInputElement>(null);
  function model(){
    loadRecording(undefined);
    view('model');
  }
  const [mode,view]=useState<AtlasMode>(initialMode ?? 'model');
  function replay(next:'flight'|'grid'){
    setTour(false);
    setHit(null);
    view(next);
  }
  const [heat, setHeat] = useState(false);
  const [revision, reset] = useState(0);
  const [history, remember] = useState<number[]>([]);
  const root = rows?.[0];
  const peak = visible.reduce((n,row)=>Math.max(n,row.total),1);
  const gradient = current && norm(current, latest?.block_grads);
  const labels = visible.map(row => (parent ? row.path.split('.').pop() : row.path) || row.kind);
  const colors = heat ? palette(visible, latest?.block_grads) : visible.map((_, i) => {
    if (i===0) return '#36ffda';
    if (i===visible.length-1) return '#ffc159';
    return `hsl(${185+129*i/visible.length},90%,72%)`;
  });
  const children = current && tree.get(current.path);
  const [solo,isolate]=useState(false);
  function enter(at=index, child?:number) {
    if (!tree.has(visible[at].path)) return;
    pick(undefined);
    setHit(null);
    setTour(false);
    setSurroundings([...surroundings,[at,visible.length-at-1]]);
    remember([...history,at]);
    navigate([...trail,visible[at].path]);
    const firstBranch=tree.get(visible[at].path)?.findIndex(r=>tree.has(r.path)) ?? -1;
    select(child ?? Math.max(0,firstBranch));
  }
  function back() {
    pick(undefined);
    setHit(null);
    setTour(false);
    isolate(false);
    select(history[history.length-1] ?? 0);
    setSurroundings(surroundings.slice(0,-1));
    remember(history.slice(0,-1));
    navigate(trail.slice(0,-1));
  }
  useEffect(() => {
    if (!parent && visible.length > 2) select(Math.floor(visible.length/2));
  }, [rows]);
  return <dialog ref={dialog} onCancel={e => {
    if(mode!=='model'){e.preventDefault();model();}
    else if (picked) {e.preventDefault();pick(undefined);} else if (parent) { e.preventDefault(); back(); } else close();
  }} onClick={e => e.stopPropagation()} aria-label={t('atlas.title')} className="lf-atlas">
    <header>
      <Box size={22} color="#65e7f8"/><strong>{t('atlas.title')}</strong>
      {(recording?.demo ?? demo) && <span className="atlas-demo">{t('atlas.demo')}</span>}
      <div className="atlas-modes">
        <button aria-pressed={mode==='model' && !heat} onClick={()=>{model();setHeat(false);}}><Layers size={15}/>{t('atlas.structure')}</button>
        {connections && <button aria-pressed={mode==='model' && measured} onClick={()=>{toggleTrace(mode!=='model'||!showTrace);model();}}>{t('atlas.observed')}</button>}
        {!demo && latest?.block_grads?.length ? <button aria-pressed={mode==='model' && heat} onClick={()=>{model();setHeat(true);}}><Activity size={15}/>{t('atlas.gradient')}</button> : null}
        {(recording || rows?.length) ? <>
          <button aria-pressed={mode==='flight'} onClick={()=>replay('flight')}><Play size={14}/>{t('atlas.flight')}</button>
          <button aria-pressed={mode==='grid'} onClick={()=>replay('grid')}>{t('atlas.grid')}</button>
        </> : null}
      </div>
      {invalid && <span role="alert">{t('atlas.invalid')}</span>}
      {recording && <span className="atlas-demo">{t('atlas.file')}</span>}
      <input hidden ref={upload} type="file" accept=".json,application/json" onChange={async e=>{
        const file=e.target.files?.[0];
        e.target.value='';
        if(!file)return;
        try{
          loadRecording(await readRecording(file));
          showError(false);
          replay('flight');
        }catch{showError(true);}
      }}/>
      <button title={t('atlas.import')} aria-label={t('atlas.import')} onClick={()=>upload.current?.click()}><FolderOpen size={16}/></button>
      {running && run && !demo && !recording && <LiveSampling run={run} started={started} step={latest?.atlas_step}/>}
      <button autoFocus className="ml-auto" onClick={close} aria-label={t('atlas.close')}><X size={18}/></button>
    </header>
    {mode!=='model' && (recording || rows?.length) ? <Suspense fallback={<p>{t('atlas.loading')}</p>}>
      <Replay recording={recording} rows={recording?.rows ?? rows!} grid={mode==='grid'} demo={recording?.demo ?? demo} run={run} step={latest?.atlas_step} running={running}/>
    </Suspense> : !current ? <div className="m-auto max-w-md space-y-4 p-6 text-center">
      <p>{t(rows ? 'atlas.empty' : 'atlas.loading')}</p>
      {rows && !demo && !running && <button className={button} onClick={()=>{setRows(undefined);setDemo(true);}}>{t('atlas.demo')}</button>}
      {rows && <button className={button} onClick={() => {setRows(undefined);refresh(retry+1);}}>{t('atlas.retry')}</button>}
    </div> : <>
      <div className="atlas-layout">
        <section className="atlas-stage">
          <Suspense fallback={null}><Scene links={measured ? connections?.links : undefined} key={revision} path={parent} onHit={setHit} paths={visible.map(r=>r.path)} colors={colors} labels={labels}
            subsets={visible.map(r=>tree.get(r.path)?.slice(0,16).map(item=>item.path) ?? [])} back={back} solo={solo} expandable={visible.map(r=>tree.has(r.path))} context={context} selected={index} select={choose} inspect={inspect} picked={picked?.path} playing={playing} enter={enter}/></Suspense>
          {hit && hovered && <HoverCard hit={hit} row={hovered} total={visible.length}
            color={colors[hit.index]} gradient={norm(hovered,latest?.block_grads)}/>}
          <div className="atlas-toolbar">
            {parent && <button onClick={back}><ChevronLeft size={16}/>{t('atlas.back')}</button>}
            <div className="min-w-0">
              <h1>{parent || root?.kind}</h1>
              <small>{visible.length} {t('atlas.modules')}　·　{t('atlas.total')} {rows?.find(r=>r.path===parent)?.total.toLocaleString()}</small>
            </div>
          </div>
          <div className="atlas-caption">
            {parent && <button aria-pressed={solo} onClick={()=>isolate(!solo)}>{t('atlas.solo')}</button>}
            <button title={t(playing?'atlas.pause':'atlas.play')} onClick={()=>play(!playing)}>
              {playing?<Pause size={15}/>:<Play size={15}/>}
            </button>
            <button title={t('atlas.reset')} onClick={()=>reset(revision+1)}><RotateCcw size={15}/></button>
            <span>{measured ? t('atlas.observed')+' · '+t('atlas.step')+' '+trace?.step+' · '+(trace?.partial ? t('atlas.incomplete') : trace?.via ? t('atlas.ops') : t('atlas.partial')) : t('atlas.flow')} {measured && facets.length>0 ? ' · '+t('atlas.ownership') : ''} · {heat ? t('atlas.legend') : t('atlas.controls')}</span>
          </div>
        </section>
        <aside ref={inspector}>
          <div className="flex items-center justify-between">
            <Layers size={16} color="#61f6e5"/>
            <small>{String(index+1).padStart(2,'0')} / {visible.length}</small>
            <div className="flex gap-1">
              <button disabled={!index} aria-label={t('atlas.prev')} onClick={()=>choose(index-1)}><ChevronLeft size={16}/></button>
              <button disabled={index===visible.length-1} aria-label={t('atlas.next')} onClick={()=>choose(index+1)}><ChevronRight size={16}/></button>
            </div>
          </div>
          {picked && <button onClick={()=>pick(undefined)}>← {visible[index].path.split('.').pop()}</button>}
          <h2 style={{color:colors[index]}}>{current.path || current.kind}</h2>
          <p>{current.kind}</p>
          {visible.length<=128 && <div className="mt-5">
            <small>{t('atlas.distribution')}</small>
            <div className="atlas-bars">
              {visible.map((row,i)=><button key={row.path} aria-pressed={i===index}
                aria-label={labels[i]} title={labels[i]+' · '+row.total.toLocaleString()}
                style={{height:Math.max(2,100*row.total/peak)+'%',background:colors[i]}}
                onClick={()=>choose(i)}/>)}
            </div>
          </div>}
          {demo && <p className="mt-4 text-xs">{t('atlas.enable')}</p>}
          <dl>
            <div><dt>{t('atlas.total')}</dt><dd>{current.total.toLocaleString()}</dd></div>
            <div><dt>{t('atlas.trainable')}</dt><dd>{current.trainable.toLocaleString()}</dd></div>
            {!demo && <><div><dt>{t('atlas.step')}</dt><dd>{latest?.step ?? '—'}</dd></div>
            {latest && <div><dt>{t('node.live_loss')}</dt><dd>{latest.loss?.toPrecision(5)} · {latest.step_ms?.toFixed(1)} ms</dd></div>}
            <div><dt>{t('atlas.gradient')}</dt><dd>{gradient?.toPrecision(5) ?? '—'}</dd></div></>}
          </dl>
          {trace?.cost && <CaptureCost cost={trace.cost} step={trace.step}/>}
          {trace?.limited && <p>{t('atlas.limited')}</p>}
          {measured && connections && <div className="mb-4 space-y-2 break-all">
            <strong className="text-teal-300">{t('atlas.calls')} · {connections.calls[inspectIndex]}</strong>
            {connections.io[inspectIndex] && <code className="block text-xs">{connections.io[inspectIndex]}</code>}
            <p>{t('atlas.observed')} · {t('atlas.step')} {trace?.step}</p>
            {!connections.details[inspectIndex].length && <p>{t('atlas.noEdges')}</p>}
            {connections.details[inspectIndex].map((line,i)=><div key={i} className="font-mono text-xs">{line}</div>)}
          </div>}
          {picked && <button className="atlas-open" onClick={()=>enter(index,tree.get(visible[index].path)?.indexOf(picked))}>
            {t('atlas.open')} · {visible[index].path.split('.').pop()} <ChevronRight size={16}/>
          </button>}
          {!picked && children && <>
            <button className="atlas-open" onClick={()=>enter()}>{t('atlas.open')} ({children.length}) <ChevronRight size={16}/></button>
            {children.map((child,i)=><button className="atlas-child" key={child.path}
              onClick={()=>{if(parent && i<16)inspect(index,i);else enter(index,i);}}>
              <span>{child.path.split('.').pop()}</span><small>{child.kind}</small>
            </button>)}
          </>}
          {current.tensors.map(item=><div key={item.name} className="mt-4 break-all rounded-lg bg-slate-800/60 p-3 font-mono">
            <div className={item.trainable?'text-violet-300':'text-slate-400'}>{item.name}</div>
            [{item.shape.join(' × ')}]<br/>{item.dtype} · {item.device}
          </div>)}
        </aside>
      </div>
      <footer>
      <nav aria-label={t('atlas.structure')}>
        {visible.map((row,i)=><button key={row.path} title={row.path} aria-label={labels[i]}
          aria-pressed={i===index} onClick={()=>choose(i)}
          ref={node=>{if(node && index===i) node.scrollIntoView({block:'nearest',inline:'nearest'});}}>
          <i style={{background:colors[i]}}/>{visible.length>12?String(i+1).padStart(2,'0'):labels[i]}
        </button>)}
      </nav>
      <input type="range" min={0} max={visible.length-1} value={index} aria-label={t('atlas.structure')}
        onChange={event=>{setTour(false);choose(Number(event.target.value));}} />
      <div className="atlas-transport">
        <button title={t('atlas.reset')} onClick={()=>{setTour(false);choose(0);reset(revision+1);}}><RotateCcw size={15}/></button>
        <button disabled={!index} aria-label={t('atlas.prev')} onClick={()=>choose(index-1)}><ChevronLeft size={18}/></button>
        <button className="atlas-tour" title={t(tour?'atlas.pause':'atlas.tour')} onClick={()=>{pick(undefined);setTour(!tour);}}>
          {tour?<Pause size={17} fill="currentColor"/>:<Play size={17} fill="currentColor"/>}
        </button>
        <button disabled={index===visible.length-1} aria-label={t('atlas.next')} onClick={()=>choose(index+1)}><ChevronRight size={18}/></button>
        <button onClick={()=>setSpeed(speed===2 ? .5 : speed*2)}>{speed}×</button>
        <span>{t('atlas.tour')}</span>
        <small className="ml-auto">{index+1} / {visible.length}</small>
      </div>
      </footer>
    </>}
  </dialog>;
}
