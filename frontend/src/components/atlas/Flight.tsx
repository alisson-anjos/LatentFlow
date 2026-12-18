import { useEffect, useRef, useState } from 'react';
import type { ModuleRow } from './graph';
import { useI18n } from '../../i18n';
import { Minus, Plus, Scan } from 'lucide-react';

interface Props {
  rows:ModuleRow[]; order:number[]; position:number; seek:(n:number)=>void;

}

// Project the ordered calls on a horizontal plane. Only visible plates are drawn.
export function Flight(props:Props){
  const {t}=useI18n();
  const canvas=useRef<HTMLCanvasElement>(null);
  const state=useRef(props);
  const [follow,setFollow]=useState(true);
  const camera=useRef({center:0,zoom:1,follow:true});
  const wake=useRef(()=>{});
  useEffect(()=>{state.current=props;camera.current.follow=follow;wake.current();},[props,follow]);
  function zoom(scale:number){
    const c=camera.current;
    c.zoom=Math.max(.08,Math.min(3,c.zoom*scale));
    wake.current();
  }
  useEffect(()=>{
    const el=canvas.current!;
    const ctx=el.getContext('2d')!;
    const c=camera.current;
    const motion=!matchMedia('(prefers-reduced-motion: reduce)').matches;
    let w=0,h=0,frame=0,last=0,hover=-1,head=state.current.position;
    c.center=head;
    const clamp=(n:number)=>Math.max(0,Math.min(state.current.order.length-1,n));
    const pitch=()=>Math.max(60,Math.min(125,w/8))*c.zoom;
    const at=(x:number)=>Math.round(c.center+(x-w/2)/pitch());
    function schedule(){if(!frame && !document.hidden)frame=requestAnimationFrame(draw);}
    wake.current=schedule;
    const resize=new ResizeObserver(()=>{
      const d=Math.min(2,devicePixelRatio);
      w=el.clientWidth;h=el.clientHeight;
      el.width=w*d;el.height=h*d;ctx.setTransform(d,0,0,d,0,0);
      schedule();
    });
    resize.observe(el);
    function draw(now:number){
      frame=0;
      const {rows,order,position}=state.current;
      const dt=Math.min(80,now-last);last=now;
      const k=motion ? 1-Math.exp(-dt/85) : 1;
      head=Math.abs(head-position)>4 ? position : head+(position-head)*k;
      if(c.follow)c.center+=(head-c.center)*k;
      c.center=clamp(c.center);
      const step=pitch(),height=Math.min(245,h*.49)*Math.min(1.25,Math.sqrt(c.zoom));
      const y=h/2,x=(i:number)=>w/2+(i-c.center)*step;
      ctx.clearRect(0,0,w,h);
      const start=clamp(at(0)-2),end=clamp(at(w)+2);
      const palette=['#34f7da','#72d7ff','#8f9bff','#bc88ff','#ee92ee','#ffc574'];
      const color=(i:number)=>palette[Math.floor((i%14)*6/14)];
      // The strands encode chronology, not inferred tensor dependencies.
      for(let j=0;j<54;j++){
        ctx.beginPath();
        const wave=(i:number)=>y+height*(.26*Math.sin(i*.68+j*12.3)+.09*Math.cos(j*5.7+i*.45));
        ctx.moveTo(x(start),wave(start));
        for(let i=start;i<end;i++)ctx.bezierCurveTo(x(i+.42),wave(i),x(i+.58),wave(i+1),x(i+1),wave(i+1));
        ctx.strokeStyle=j%3===0?'#62f6ef44':'#a19af933';ctx.lineWidth=.85;ctx.stroke();
        const point=head-(j%13)*.065,lo=Math.floor(point),u=point-lo;
        if(point>=0 && point<end){
          ctx.fillStyle=j%2?'#68f6ea':'#e2d4ff';
          ctx.fillRect(x(point),wave(lo)+(wave(lo+1)-wave(lo))*u*u*(3-2*u),1.6,1.6);
        }
      }
      for(let i=start;i<=end;i++){
        const row=rows[order[i]],active=i===position;
        const ink=active?'#51ffe2':color(i);
        const width=Math.min(58,step*.42),tall=height*(row.stack ? .63 : row.tensors.length ? .79 : 1);
        ctx.save();ctx.translate(x(i),y);ctx.transform(1,-.45,0,1,0,0);
        ctx.fillStyle=ink+(active?'38':'22');ctx.fillRect(-width/2,-tall/2,width,tall);
        ctx.lineWidth=active?2:1;ctx.strokeStyle=active||hover===i?'#edffff':ink+'bc';
        ctx.shadowColor=ink;ctx.shadowBlur=active?16:5;ctx.strokeRect(-width/2,-tall/2,width,tall);
        ctx.shadowBlur=0;ctx.fillStyle=ink;
        for(let a=1;a<width;a+=2.6)for(let b=1;b<tall;b+=3.1){
          const seed=Math.imul(Math.floor(a*31)*773+Math.floor(b*17)*113+i,2654435761)>>>0;
          ctx.globalAlpha=.15+.85*((seed^(seed>>>16))&255)/255;
          ctx.fillRect(a-width/2,b-tall/2,1.45,1.45);
        }
        ctx.restore();
        if(step>=73 || hover===i || active){
          ctx.textAlign='center';ctx.font='11px ui-monospace,monospace';ctx.fillStyle=ink;
          ctx.fillText((row.path.split('.').pop()||row.kind).slice(0,18),x(i),y+(i%2?1:-1)*(height*.67+12),Math.max(65,step-4));
        }
      }
      ctx.save();
      const xx=x(head);
      const glow=ctx.createRadialGradient(xx,y,0,xx,y,40);
      glow.addColorStop(0,'#eaffff');glow.addColorStop(.17,'#44ffea99');glow.addColorStop(1,'#27ffed00');
      ctx.fillStyle=glow;ctx.fillRect(xx-40,y-40,80,80);
      ctx.beginPath();ctx.arc(xx,y,4,0,Math.PI*2);ctx.fillStyle='white';ctx.fill();
      ctx.restore();
      if(hover>=0 && hover<order.length){
        const label=rows[order[hover]].path||rows[order[hover]].kind;
        ctx.font='12px monospace';ctx.textAlign='center';
        const len=Math.min(w-8,ctx.measureText(label).width+24);
        const px=Math.max(len/2,Math.min(w-len/2,x(hover)));
        ctx.fillStyle='#13283a';ctx.fillRect(px-len/2,6,len,28);
        ctx.fillStyle='#b4fff5';ctx.fillText(label,px,24,len-10);
      }
      if(Math.abs(head-position)>.001 || (c.follow && Math.abs(head-c.center)>.001))schedule();
    }
    let drag:number|undefined,origin=0;
    el.onpointerdown=e=>{drag=e.clientX;origin=c.center;el.setPointerCapture(e.pointerId);};
    el.onpointermove=e=>{
      if(drag!==undefined && Math.abs(drag-e.clientX)>3){
        setFollow(false);c.follow=false;c.center=clamp(origin+(drag-e.clientX)/pitch());hover=-1;
      }else hover=at(e.offsetX);
      schedule();
    };
    el.onpointerup=e=>{
      if(drag!==undefined && Math.abs(e.clientX-drag)<4){
        const i=at(e.offsetX);
        if(i===clamp(i))state.current.seek(i);
      }
      drag=undefined;
    };
    el.onpointercancel=()=>{drag=undefined;};
    el.onpointerleave=()=>{hover=-1;schedule();};
    el.onwheel=e=>{e.preventDefault();zoom(Math.exp(-e.deltaY*.0015));};
    document.addEventListener('visibilitychange',schedule);
    return ()=>{resize.disconnect();cancelAnimationFrame(frame);document.removeEventListener('visibilitychange',schedule);};
  },[]);
  return <>
    <canvas className="lf-flight" ref={canvas} aria-label={t('atlas.flight')}/>
    <div className="flight-camera">
      <button aria-pressed={follow} onClick={()=>setFollow(true)}>{t('atlas.follow')}</button>
      <button aria-pressed={!follow} onClick={()=>setFollow(false)}>{t('atlas.pan')}</button>
      <button aria-label={t('atlas.reset')} onClick={()=>{camera.current.zoom=1;setFollow(true);wake.current();}}><Scan size={15}/></button>
      <button aria-label={t('atlas.zoomOut')} onClick={()=>zoom(.75)}><Minus size={15}/></button>
      <button aria-label={t('atlas.zoomIn')} onClick={()=>zoom(1.33)}><Plus size={15}/></button>
    </div>
  </>;
}
