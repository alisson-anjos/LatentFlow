import { useEffect, useRef, useState } from 'react';
import type { ModuleRow } from './graph';

export interface Frame {
  step:number;
  order:number[];
  partial?:boolean;
  limited?:boolean;
  grads?:number[];
  loss?:number;
  ms?:number;
  vram?:number;
}

export function useReplay(run:string|null|undefined, step:number|undefined) {
  const [frames,setFrames]=useState<Frame[]>([]);
  const [error,setError]=useState(false);
  const [retry,request]=useState(0);
  const last=useRef(0);
  const wanted=useRef(0);
  wanted.current=step ?? 0;
  // Do not cancel a slow response every time the trainer finishes another step.
  const loading=useRef(false);
  const controller=useRef<AbortController>();
  useEffect(()=>()=>{controller.current?.abort();loading.current=false;},[]);
  useEffect(()=>{
    if(!run || !step || last.current>=step || loading.current)return;
    const abort=new AbortController();
    controller.current=abort;
    loading.current=true;
    async function read(){
      try {
        const response=await fetch('/api/runs/'+encodeURIComponent(run!)+'/atlas/replay?after='+last.current,{signal:abort.signal});
        if(!response.ok)throw Error();
        const batch:Frame[]=await response.json();
        if(abort.signal.aborted)return;
        setError(false);
        if(batch.length){
          last.current=batch[batch.length-1].step;
          setFrames(old=>{
            const next=[...old,...batch].slice(-64);
            let calls=0;
            for(let i=next.length-1;i>=0;i--){
              calls+=next[i].order.length;
              if(calls>300000)return next.slice(i+1);
            }
            return next;
          });
        }
      } catch {
        if(!abort.signal.aborted)setError(true);
      } finally {
        if(controller.current===abort){
          loading.current=false;
          if(!abort.signal.aborted && wanted.current>step!)request(n=>n+1);
        }
      }
    }
    void read();
  },[run,step,retry]);
  return {frames,error,reload:()=>request(n=>n+1)};
}

export function downloadReplay(rows:ModuleRow[],frames:Frame[],demo:boolean) {
  const data=JSON.stringify({format:'latentflow.replay.v1',demo,rows,frames});
  const url=URL.createObjectURL(new Blob([data],{type:'application/json'}));
  const link=document.createElement('a');
  link.href=url;
  link.download='atlas-'+(demo?'demo':frames[frames.length-1].step)+'.json';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}

export interface Recording {rows:ModuleRow[];frames:Frame[];demo:boolean}

export async function readRecording(file:File):Promise<Recording>{
  if(file.size>32*1024*1024)throw Error();
  const data=JSON.parse(await file.text());
  if(data?.format!=='latentflow.replay.v1' || typeof data.demo!=='boolean' ||
    !Array.isArray(data.rows) || !data.rows.length || !Array.isArray(data.frames) ||
    !data.frames.length || data.frames.length>65)throw Error();
  const {rows,frames}:Recording=data;
  for(const row of rows){
    if(typeof row.path!=='string'||typeof row.kind!=='string'||!Number.isFinite(row.total)||
       !Array.isArray(row.tensors)||!row.tensors.every(w=>typeof w.name==='string'&&typeof w.dtype==='string'&&
         Array.isArray(w.shape)&&w.shape.every(Number.isFinite)))throw Error();
  }
  let previous=-1;
  for(const f of frames){
    if(!Number.isSafeInteger(f.step)||f.step<=previous||!Array.isArray(f.order)||!f.order.length||
       f.order.length>Math.max(65536,rows.length)||!f.order.every(n=>Number.isInteger(n)&&n>=0&&n<rows.length)||
       ![f.ms,f.loss,f.vram].every(n=>n===undefined||Number.isFinite(n))||
       (f.grads!==undefined && (!Array.isArray(f.grads)||!f.grads.every(Number.isFinite))))throw Error();
    previous=f.step;
  }
  return data;
}
