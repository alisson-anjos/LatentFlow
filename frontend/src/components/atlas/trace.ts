import { useEffect, useMemo, useState } from 'react';
import type { ModuleRow } from './graph';

type Edge = [number,number,number,number[],string,string[]?];
type TensorSpec = [number[],string];
type Trace = {
  step:number; calls:[number,number][]; edges:Edge[]; via?:Edge[];
  io?:Record<number,{input?:TensorSpec;output?:TensorSpec}>;
  partial?:boolean; limited?:boolean; cost?:Record<string,number>;
};

// The websocket carries only a step number. Coalesce newer samples while fetching.
export function useTrace(run:string | null | undefined, step:number | undefined) {
  const [trace,setTrace]=useState<Trace>();
  const [busy, setBusy]=useState(false);
  const [attempted,setAttempted]=useState(0);
  useEffect(()=>{
    if(!run || !step || busy || attempted>=step)return;
    setBusy(true);
    setAttempted(step);
  },[run,step,busy,attempted]);
  useEffect(()=>{
    if(!busy || !run)return;
    const controller=new AbortController();
    fetch('/api/runs/'+encodeURIComponent(run)+'/atlas/trace',{signal:controller.signal})
      .then(async r=>r.ok ? r.json() : null)
      .then(data=>{
        if(!controller.signal.aborted && Array.isArray(data?.calls) && Array.isArray(data?.edges)){
          setTrace(data);
          setAttempted(previous=>Math.max(previous,data.step));
        }
      }).catch(()=>{}).finally(()=>{if(!controller.signal.aborted)setBusy(false);});
    return ()=>controller.abort();
  },[run,busy]);
  return trace;
}

export function useConnections(trace:Trace|undefined,rows:ModuleRow[]|undefined,visible:ModuleRow[],facets:ModuleRow[]) {
  return useMemo(()=>{
    if(!trace || !rows)return;
    const displayed=[...visible,...facets];
    const indices=new Map(displayed.map((row,i)=>[row.path,i]));
    const owners=rows.map(({path})=>{
      while(path && !indices.has(path))path=path.split('.').slice(0,-1).join('.');
      return indices.get(path);
    });
    const calls=new Map(trace.calls);
    const links=new Map<string,[number,number]>();
    const details=displayed.map(()=>[] as string[]);
    for(const [a,b,n,shape,dtype,ops] of [...trace.edges,...(trace.via ?? [])]){
      const from=owners[a],to=owners[b];
      if(from===to || (from===undefined && to===undefined))continue;
      if(from!==undefined && to!==undefined)links.set(from+'-'+to,[from,to]);
      const via=ops?.length ? ' → '+ops.map(op=>op.replace(/^aten::/,'')).join(' → ') : '';
      const text=rows[a].path+via+' → '+rows[b].path+' × '+n+' · ['+shape.join(' × ')+'] '+dtype;
      if(from!==undefined)details[from].push(text);
      if(to!==undefined)details[to].push(text);
    }
    const ids=new Map(rows.map((row,i)=>[row.path,i]));
    const format=(spec?:TensorSpec)=>spec ? '['+spec[0].join(' × ')+'] '+spec[1] : '—';
    return {links:[...links.values()],details,
      calls:displayed.map(row=>calls.get(ids.get(row.path)!) ?? 0),
      io:displayed.map(row=>{
        const pair=trace.io?.[ids.get(row.path)!];
        return pair ? format(pair.input)+' → '+format(pair.output) : null;
      })};
  },[trace,rows,visible,facets]);
}
