import { useEffect, useRef, useState } from 'react';
import * as T from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { useI18n } from '../../i18n';
import { expandedLayout, layout } from './projection';
import { matrixMaterial, strands } from './lattice';

import type { Hit } from './HoverCard';

interface Props {
  inspect:(index:number,child:number)=>void;
  picked?:string;
  onHit: (hit:Hit|null)=>void;
  paths: string[];
  path:string;
  links?: [number,number][];
  context?: [number,number];
  colors: string[];
  labels: string[];
  selected: number;
  select: (index: number) => void;
  playing: boolean;
  enter: (index: number, child?:number) => void;
  expandable: boolean[];
  subsets: string[][];
  back: () => void;
  solo: boolean;
}

export default function Scene(props: Props) {
  const { t } = useI18n();
  const engine=useRef<T.WebGLRenderer|null>(null);
  const previous=useRef<{path:string; paths:string[]; positions:T.Matrix4[]; colors:string[]; outer:T.Matrix4[]; left:number}>();
  const pose = useRef(new T.Vector3(8,4.52,14.65));
  const host = useRef<HTMLDivElement>(null);
  const endpoints = useRef<HTMLDivElement>(null);
  const markers=useRef<HTMLDivElement>(null);
  const captions=useRef<HTMLDivElement>(null);
  const tag = useRef<HTMLDivElement>(null);
  const [failed, setFailed] = useState(false);
  const state = useRef(props);
  const wake = useRef(() => {});
  useEffect(() => { state.current = props; wake.current(); }, [props]);
  const count = props.colors.length;
  const [left,right] = props.context ?? [0,0];
  const topology=JSON.stringify(props.links);
  const shape=props.subsets.map(group=>group.length).join(",");
  const nested = !!props.context;

  useEffect(()=>()=>{
    engine.current?.dispose();
    engine.current?.domElement.remove();
    engine.current=null;
  },[]);
  useEffect(() => {
    const el = host.current;
    if (!el || !count) return;
    let renderer: T.WebGLRenderer;
    try { renderer = engine.current ?? new T.WebGLRenderer({ antialias:true, alpha:true }); }
    catch { setFailed(true); return; }
    const canvas = renderer.domElement;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, count>128 ? 1 : count>64 ? 1.5 : 2));
    engine.current=renderer;
    if(!canvas.parentNode)el.appendChild(canvas);
    const scene = new T.Scene();
    const camera = new T.OrthographicCamera(-1,1,1,-1,.1,200);
    camera.position.copy(pose.current);
    const orbit = new OrbitControls(camera, canvas);
    orbit.minZoom = .5;
    orbit.maxZoom = 14;
    orbit.enableDamping = true;
    orbit.enablePan = false;

    const geometry = new T.PlaneGeometry(1.65,3.86);
    geometry.rotateY(Math.PI/2);
    const face = matrixMaterial();
    const plates = new T.InstancedMesh(geometry, face, count);
    plates.frustumCulled = false;
    const edgeGeo = new T.EdgesGeometry(geometry);
    const edgeMat = new T.LineBasicMaterial({color:0xffffff});
    const outline = new T.LineSegments(edgeGeo,edgeMat);
    const expanded=expandedLayout(nested ? state.current.subsets.map(group=>group.length) : []);
    const slots = nested ? expanded.slots : layout(count,false);
    if(!nested && count>4){
      face.uniforms.gain.value=.68;
    }
    const flow = strands(slots,expanded.facets,props.links);
    scene.add(plates, outline, flow.group);
    const matrix = new T.Matrix4(), tint = new T.Color(), anchor = new T.Vector3();
    const white=new T.Color(0xffffff);
    const motion = !matchMedia('(prefers-reduced-motion: reduce)').matches;

    // Keep the immediate parent stack in view while inspecting its children.
    let pickedChild:number|undefined;
    const accentMat=face.clone();
    accentMat.uniforms.gain.value=1.55;
    const ends = new T.InstancedMesh(geometry,accentMat,2);
    if(!nested && count>4)scene.add(ends);
    const detailCount = expanded.facets.length;
    const facets = new T.InstancedMesh(geometry,accentMat,detailCount);
    facets.frustumCulled=false;
    if(detailCount)scene.add(facets);
    const ghostMat = face.clone();
    ghostMat.uniforms.gain.value=.48;
    const neighbors = new T.InstancedMesh(geometry,ghostMat,left+right);
    if(left+right) {
      for(let i=0;i<left+right;i++) {
        const side=i<left?-1:1;
        const n=i<left?left:right;
        const offset=i<left?left-i-1:i-left;
        matrix.makeScale(1,.42,.49).setPosition(side*(5+offset*1.75/n),0,0);
        neighbors.setMatrixAt(i,matrix);
        neighbors.setColorAt(i,tint.set(side<0?'#52c9ff':'#ac75ff'));
      }
      scene.add(neighbors);
    }

    if(nested) flow.group.scale.x = 1;
    flow.group.visible = count > 1 || nested;

    const old=previous.current;
    const origin=old?.paths.indexOf(props.path) ?? -1;
    const folded=old ? props.paths.indexOf(old.path) : -1;
    const expanding=!!old && origin>=0 && old.positions.length===left+right+1;
    const collapsing=!!old && folded>=0 && old.outer.length===count-1;
    const startX=expanding ? old!.positions[origin].elements[12] : 0;
    const destinations=Array.from({length:left+right},(_,i)=>{const m=new T.Matrix4();neighbors.getMatrixAt(i,m);return m;});
    const interpolate=(from:T.Matrix4,to:T.Matrix4,k:number)=>{
      for(const j of [0,5,10,12,13,14])to.elements[j]=T.MathUtils.lerp(from.elements[j],to.elements[j],k);
    };
    let progress=motion && (expanding || collapsing) ? 0 : 1;
    let opening=progress;
    let warped=false;
    const offsets=new Array<number>(count);
    const folding=new T.InstancedMesh(geometry,ghostMat,collapsing ? old!.positions.length : 0);
    if(collapsing)scene.add(folding);
    folding.frustumCulled=false;
    let zoomGoal=1;
    let frame = 0, before = 0, elapsed = 0, hover = -1;
    function schedule() {
      if (!document.hidden && !frame) frame = requestAnimationFrame(draw);
    }
    let pendingPointer: PointerEvent | undefined;
    function draw(now: number) {
      frame = 0;
      const {colors, selected, labels, playing} = state.current;
      const dt = Math.min(50,now-before);
      before = now;
      if (playing) elapsed += dt;
      const moving = orbit.update();
      neighbors.visible=!state.current.solo;
      const zoom = (state.current.solo ? 1.37 : 1)*zoomGoal;
      const delta=zoom-camera.zoom;
      camera.zoom+=delta*(motion ? 1-Math.exp(-dt/110) : 1);
      camera.updateProjectionMatrix();
      progress=Math.min(1,progress+dt/640);
      opening=progress*progress*(3-2*progress);
      const shift=startX*(1-opening);
      const settling=progress<1 || Math.abs(delta)>.001;
      if(collapsing && old){
        folding.visible=progress<1;
        if(folding.visible){
          ghostMat.uniforms.gain.value=1-opening;
          old.positions.forEach((source,i)=>{
            matrix.makeScale(1,slots[folded].h,slots[folded].w).setPosition(slots[folded].x,0,0);
            interpolate(source,matrix,opening);
            folding.setMatrixAt(i,matrix);
            folding.setColorAt(i,tint.set(old.colors[i]));
          });
          folding.instanceMatrix.needsUpdate=true;
          if(folding.instanceColor)folding.instanceColor.needsUpdate=true;
        }
      }
      if(expanding && old && !warped){
        ghostMat.uniforms.gain.value=.68-.2*opening;
        destinations.forEach((dest,i)=>{
          const source=i<left?i:i+1;
          matrix.copy(dest);
          interpolate(old.positions[source],matrix,opening);
          neighbors.setMatrixAt(i,matrix);
          neighbors.setColorAt(i,tint.set(old.colors[source]));
        });
        neighbors.instanceMatrix.needsUpdate=true;
        if(neighbors.instanceColor)neighbors.instanceColor.needsUpdate=true;
        neighbors.frustumCulled=false;
      }
      const spread=expanding ? opening : 1;
      const focus = hover >= 0 ? hover : selected;
      expanded.facets.forEach(({parent,x,y,width},i)=>{
        matrix.makeScale(1,.17*spread,.52*width*spread).setPosition(shift+x*spread,y*spread,0);
        facets.setMatrixAt(i,matrix);
        const path=state.current.subsets[parent][expanded.facets[i].child];
        const focused=path===state.current.picked || (hover===parent && pickedChild===expanded.facets[i].child);
        facets.setColorAt(i,tint.set(colors[parent]).lerp(white,focused ? .75 : .18).multiplyScalar(focused?2:1));
      });
      for (let i=0;i<count;i++) {
        const slot = slots[i];
        matrix.makeScale(1,slot.h,slot.w).setPosition(slot.x,0,0);
        if(expanding && old) interpolate(old.positions[origin],matrix,opening);
        if(collapsing && old && i!==folded) interpolate(old.outer[i<folded?i:i-1],matrix,opening);
        const x=matrix.elements[12];
        offsets[i]=x;
        if(!nested && count>4 && (!i || i===count-1)){
          const end=i===0?0:1;
          ends.setMatrixAt(end,matrix);
          ends.setColorAt(end,tint.set(colors[i]));
          ends.instanceMatrix.needsUpdate=true;
          if(ends.instanceColor)ends.instanceColor.needsUpdate=true;
        }
        plates.setMatrixAt(i,matrix);
        plates.setColorAt(i,tint.set(colors[i]).multiplyScalar(i===focus ? 1.5 : .85));
        if(i===focus) {
          outline.position.x=x;
          outline.scale.set(1,slot.h,slot.w);
          anchor.set(x,1.93*slot.h,0);
        }
      }
      if(detailCount){
        facets.instanceMatrix.needsUpdate=true;
        if(facets.instanceColor)facets.instanceColor.needsUpdate=true;
      }
      plates.instanceMatrix.needsUpdate=true;
      if (plates.instanceColor) plates.instanceColor.needsUpdate=true;
      plates.computeBoundingSphere();
      if((expanding || collapsing) && !warped){
        flow.warp(offsets);
        warped=progress===1;
      }
      if(captions.current)captions.current.style.opacity=String(spread);
      flow.update(elapsed);
      renderer.render(scene,camera);
      if (endpoints.current && !nested && count>4) {
        const markers=endpoints.current.children;
        for(const i of [0,count-1]){
          const label=markers[i===0?0:1] as HTMLElement;
          const slot=slots[i];
          const pos=new T.Vector3(slot.x,1.93*slot.h,0).project(camera);
          label.style.left=(pos.x+1)*50+'%';
          label.style.top=(1-pos.y)*50+'%';
          label.hidden=focus===i;
        }
      }
      if(markers.current){
        const layer=markers.current;
        layer.style.opacity=String(spread);
        expanded.facets.forEach(({x,y},i)=>{
          const label=layer.children[i] as HTMLElement;
          if(!label)return;
          const point=new T.Vector3(shift+x*spread,y*spread,0).project(camera);
          label.style.left=(point.x+1)*50+'%';
          label.style.top=(1-point.y)*50+'%';
        });
      }
      if (captions.current) {
        slots.forEach((slot,i)=>{
          const label=captions.current!.children[i] as HTMLElement;
          const point=new T.Vector3(slot.x*opening,(i%2 ? 1 : -1)*(slot.h*1.93+.68),0).project(camera);
          label.style.left=(1+point.x)*50+'%';
          label.style.top=(1-point.y)*50+'%';
          label.hidden=i===focus;
        });
      }
      if (tag.current) {
        tag.current.hidden=hover>=0 || progress<.95;
        anchor.project(camera);
        tag.current.textContent=hover>=0 && pickedChild!==undefined ?
          state.current.subsets[focus][pickedChild] : labels[focus];
        tag.current.style.left=(anchor.x+1)*50+'%';
        tag.current.style.top=(1-anchor.y)*50+'%';
      }
      if (progress===1 && pendingPointer) {
        const pointer=pendingPointer;
        pendingPointer=undefined;
        hoverAt(pointer);
      }
      if (moving || playing || settling) schedule();
    }
    function visibility() {
      cancelAnimationFrame(frame);
      frame=0;
      before=performance.now();
      schedule();
    }
    document.addEventListener('visibilitychange',visibility);
    wake.current=schedule;
    orbit.addEventListener('change',schedule);
    const resize = new ResizeObserver(() => {
      const w=el.clientWidth,h=el.clientHeight;
      if (!w || !h) return;
      const k=Math.max(7.4/Math.max(1,w-56),3.35/Math.max(1,h-115));
      Object.assign(camera,{left:-w*k,right:w*k,top:h*k,bottom:-h*k});
      camera.updateProjectionMatrix();
      renderer.setSize(w,h);
      schedule();
    });
    resize.observe(el);
    const start = new T.Vector2();
    function pick(e: MouseEvent) {
      pickedChild=undefined;
      const r=canvas.getBoundingClientRect();
      const ray=new T.Raycaster();
      ray.setFromCamera(new T.Vector2(2*(e.clientX-r.left)/r.width-1,1-2*(e.clientY-r.top)/r.height),camera);
      if(detailCount){
        facets.computeBoundingSphere();
        const facet=ray.intersectObject(facets)[0]?.instanceId;
        if(facet!==undefined){
          pickedChild=expanded.facets[facet].child;
          return expanded.facets[facet].parent;
        }
      }
      const hits=ray.intersectObject(plates);
      let nearest=-1, distance=Infinity;
      const center=new T.Vector3();
      for(const hit of hits){
        const id=hit.instanceId!;
        plates.getMatrixAt(id,matrix);
        center.setFromMatrixPosition(matrix).project(camera);
        const d=Math.hypot((center.x+1)*r.width/2-e.clientX+r.left,(1-center.y)*r.height/2-e.clientY+r.top);
        if(d<distance){nearest=id;distance=d;}
      }
      return nearest;
    }
    orbit.enableZoom=false;
    let lastWheel=-Infinity;
    function wheel(e:WheelEvent){
      clearHit();
      e.preventDefault();
      const i=pick(e);
      if(performance.now()-lastWheel<280)return;
      if(e.deltaY<0 && i>=0 && state.current.expandable[i]){
        lastWheel=performance.now();
        state.current.enter(i,pickedChild);
      }else if(e.deltaY>0 && nested && zoomGoal<=1){
        lastWheel=performance.now();
        state.current.back();
      }else{
        zoomGoal=T.MathUtils.clamp(zoomGoal*Math.exp(-e.deltaY*.0018),.6,8);
        schedule();
      }
    }
    canvas.addEventListener('wheel',wheel,{passive:false});
    let pinch=0;
    function gap(e:TouchEvent){
      const [a,b]=[e.touches[0],e.touches[1]];
      return Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY);
    }
    canvas.ontouchstart=e=>{pinch=e.touches.length===2?gap(e):0;};
    canvas.ontouchmove=e=>{
      if(!pinch || e.touches.length!==2)return;
      const next=gap(e);
      zoomGoal=T.MathUtils.clamp(zoomGoal*next/pinch,.6,8);
      pinch=next;
      schedule();
    };
    const clearHit=()=>{
      pendingPointer=undefined;
      hover=-1;
      pickedChild=undefined;
      canvas.style.cursor='grab';
      state.current.onHit(null);
      schedule();
    };
    canvas.onpointerdown=e=>{start.set(e.clientX,e.clientY);clearHit();};
    // Keep one owner for hover. Crossing a label leaves the canvas but not the scene.
    function hoverAt(e:PointerEvent){
      if(e.buttons || e.pointerType==='touch'){clearHit();return;}
      if(progress<1){pendingPointer=e;return;}
      const rect=canvas.getBoundingClientRect();
      const target=document.elementFromPoint(e.clientX,e.clientY);
      const label=target?.closest<HTMLButtonElement>('button[data-facet]');
      if(label && markers.current?.contains(label)){
        const part=expanded.facets[Number(label.dataset.facet)];
        if(!part){clearHit();return;}
        hover=part.parent;
        pickedChild=part.child;
      }else if(target===canvas){
        hover=pick(e);
      }else{clearHit();return;}
      if(hover<0){clearHit();return;}
      canvas.style.cursor='pointer';
      plates.getMatrixAt(hover,matrix);
      const part=pickedChild===undefined ? undefined : expanded.facets.find(f=>f.parent===hover && f.child===pickedChild);
      const pin=new T.Vector3(part?.x ?? matrix.elements[12],part?.y ?? matrix.elements[5]*1.35,0).project(camera);
      state.current.onHit({index:hover,child:pickedChild,
        x:50*(1+pin.x),
        y:100*T.MathUtils.clamp((1-pin.y)*rect.height/2,90,Math.max(90,rect.height-130))/rect.height});
      schedule();
    }
    el.addEventListener('pointermove',hoverAt);
    el.addEventListener('pointerover',hoverAt);
    el.addEventListener('pointerleave',clearHit);
    el.addEventListener('pointercancel',clearHit);
    canvas.onclick=e=>{
      if(start.distanceTo(new T.Vector2(e.clientX,e.clientY))>5)return;
      const i=pick(e);
      if(i<0)return;
      hover=-1;
      if(pickedChild!==undefined) state.current.inspect(i,pickedChild);
      else if(state.current.expandable[i]) state.current.enter(i);
      else state.current.select(i);
    };
    schedule();
    return ()=>{
      cancelAnimationFrame(frame);
      document.removeEventListener('visibilitychange',visibility);
      resize.disconnect();
      const snapshot=(mesh:T.InstancedMesh)=>Array.from({length:mesh.count},(_,i)=>{
        const m=new T.Matrix4();
        mesh.getMatrixAt(i,m);
        return m;
      });
      previous.current={path:props.path,paths:props.paths,colors:props.colors,
        positions:snapshot(plates),outer:snapshot(neighbors),left};
      pose.current.copy(camera.position);
      el.removeEventListener('pointermove',hoverAt);
      el.removeEventListener('pointerover',hoverAt);
      el.removeEventListener('pointerleave',clearHit);
      el.removeEventListener('pointercancel',clearHit);
      canvas.removeEventListener('wheel',wheel);
      orbit.dispose();
      [flow,folding,ends,accentMat,facets,neighbors,ghostMat,plates,face,geometry,edgeGeo,edgeMat].forEach(item=>item.dispose());

    };
  },[count,left,right,nested,shape,props.path,topology]);
  return <div ref={host} className="absolute inset-0 grid place-items-center overflow-hidden">
    {nested && !failed && <div ref={markers} className="atlas-facets">
      {props.subsets.flatMap((group,i)=>group.map((path,j)=>({path,i,j}))).map(({path,i,j},facet)=>
        <button key={path} type="button" aria-label={path} aria-pressed={props.picked===path}
          data-facet={facet} onClick={()=>props.inspect(i,j)}>
          {path.split('.').pop()}
        </button>)}
    </div>}
    {nested && count<=10 && !failed && <div ref={captions} className="atlas-captions">
      {props.labels.map((name,i)=><span key={i} style={{color:props.colors[i]}}>{name}</span>)}
    </div>}
    {!nested && count>4 && !failed && <div ref={endpoints} className="atlas-endpoints">
      <span>{props.labels[0]}</span><span>{props.labels[count-1]}</span>
    </div>}
    {failed ? t('atlas.webgl') : <div className="atlas-tag" ref={tag}/>}
  </div>;
}
