import * as T from 'three';

// Procedural dots stay sharp as the projected size of each cell changes.
export function matrixMaterial() {
  return new T.ShaderMaterial({
    transparent:true, depthWrite:false, side:T.DoubleSide, blending:T.AdditiveBlending,
    uniforms:{ gain:{value:1} },
    vertexShader:`
      varying vec2 coord;
      varying vec3 ink;
      void main(){
        coord=uv;
        ink=instanceColor;
        gl_Position=projectionMatrix*modelViewMatrix*instanceMatrix*vec4(position,1.);
      }`,
    fragmentShader:`
      varying vec2 coord;
      varying vec3 ink;
      uniform float gain;
      void main(){
        vec2 cell=coord*vec2(32.,64.);
        vec2 px=max(fwidth(cell),vec2(.001));
        vec2 dist=min(cell,vec2(32.,64.)-cell)/px;
        float edge=exp(-min(dist.x,dist.y)*1.28);
        float seed=fract(sin(dot(floor(cell),vec2(27.1,83.7)))*16423.3);
        float r=length(fract(cell)-.5);
        float dotLight=1.-smoothstep(.06,.22+min(.25,px.y*.35),r);
        float grid=mix(dotLight,.12,smoothstep(.35,1.1,max(px.x,px.y)));
        float fleck=fract(sin(dot(floor(cell*3.),vec2(57.21,17.38)))*12237.3);
        float intensity=.065+edge*.88+grid*(.18+.8*seed)+.54*pow(fleck,15.);
        vec3 pigment=mix(pow(ink,vec3(.48)),vec3(1.),.14+.62*pow(seed,12.));
        gl_FragColor=vec4(pigment,intensity*gain);
      }`
  });
}

// Illustrative bundles, independent of weights and activation telemetry.
export function strands(slots: {x:number; h:number; w:number}[], facets:{parent:number;x:number;y:number}[], links?:[number,number][]) {
  const group = new T.Group();
  const paths:T.Vector3[][]=[];
  const xyz:number[]=[], rgb:number[]=[];
  const nodes=[{x:-7.5,h:0,w:0},...slots,{x:7.5,h:0,w:0}];
  const tone=(i:number)=>new T.Color(i<=1?'#18ffe1':i>=nodes.length-2?'#ffbf45':
    `hsl(${183+111*(i-2)/Math.max(1,slots.length-1)},100%,70%)`);
  let seed=341;
  function random() {
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    return seed/4294967296-.5;
  }
  const complexity=Math.max(nodes.length,links?.length ?? 0);
  const steps=complexity>512 ? 6 : complexity>128 ? 10 : 16;
  const budget=Math.max(128,Math.min(1600,Math.floor(64000/Math.max(1,complexity))));
  const hierarchyGeo=new T.BufferGeometry();
  const hierarchyMat=new T.LineDashedMaterial({color:0x96aacc,opacity:.65,transparent:true,
    dashSize:.06,gapSize:.055,depthWrite:false});
  if(links){
    // Gray dashes show ownership, even if a call yielded no captured edge.
    const segments:T.Vector3[]=[];
    for(const child of facets){
      segments.push(new T.Vector3(slots[child.parent].x,0,0),new T.Vector3(child.x,child.y,0));
    }
    if(segments.length){
      hierarchyGeo.setFromPoints(segments);
      const hierarchy=new T.LineSegments(hierarchyGeo,hierarchyMat);
      hierarchy.computeLineDistances();
      group.add(hierarchy);
    }
    const ports=[...slots.map(s=>({x:s.x,y:0})),...facets];
    const degree=new Map<number,number>();
    for(const [a,b] of links)degree.set(a,(degree.get(a)??0)+1);
    const startColor=new T.Color('#4bf4e4'),endColor=new T.Color('#b288ff');
    for(const [a,b] of links){
      const from=ports[a],to=ports[b];
      if(!from || !to)continue;
      const span=Math.abs(to.x-from.x);
      const side=a%2===0 ? 1 : -1;
      const fan=(degree.get(a)??0)>3;
      const lane=fan ? ((b%11)-5)*.24 : side*.5;
      const y1=a<slots.length ? lane : from.y;
      const y2=b<slots.length ? lane : to.y;
      const bow=(fan ? lane*.6 : side*.38)*Math.min(1,span);
      const start=new T.Vector3(from.x,y1,.05);
      const end=new T.Vector3(to.x,y2,.05);
      const bend=(end.x-start.x)*.36;
      const c1=new T.Vector3(start.x+bend,y1+bow,.55);
      const c2=new T.Vector3(end.x-bend,y2+bow,.55);
      addCurve(new T.CubicBezierCurve3(start,c1,c2,end),startColor,endColor);
    }
  }
  for(let n=1;!links && n<nodes.length;n++){
    const a=nodes[n-1],b=nodes[n];
    const span=b.x-a.x;
    const density=facets.length ? Math.min(28,Math.ceil(1000/nodes.length)) : Math.min(190,Math.max(2,Math.floor(span*(span<1 ? 36 : 105))),Math.ceil(1700*span/15)+8);
    const ca=tone(n-1),cb=tone(n);
    for(let i=0;i<Math.min(density,Math.ceil(budget/nodes.length));i++){
      const first=new T.Vector3(a.x,random()*3.8*a.h,random()*1.62*a.w);
      const last=new T.Vector3(b.x,random()*3.8*b.h,random()*1.62*b.w);
      const offset=new T.Vector3(span*.42,random()*.32,random()*.23);
      if(!a.h || !b.h)offset.y*=.15;
      const curve=new T.CubicBezierCurve3(first,first.clone().add(offset),last.clone().sub(offset),last);
      addCurve(curve,ca,cb);
    }
  }
  // Draw only containment links here, never inferred attention or residual operations.
  for(const facet of links ? [] : facets){
    const from=slots[facet.parent];
    const c=tone(facet.parent+1);
    for(let i=0;i<Math.min(42,Math.ceil(1000/facets.length));i++){
      const start=new T.Vector3(from.x,random()*from.h*3.7,random()*from.w*1.6);
      const end=new T.Vector3(facet.x,facet.y+random()*.62,random()*.76);
      const tangent=new T.Vector3((facet.x-from.x)*.5,0,0);
      addCurve(new T.CubicBezierCurve3(start,start.clone().add(tangent),end.clone().sub(tangent),end),c,c);
    }
  }
  function addCurve(curve:T.CubicBezierCurve3,ca:T.Color,cb:T.Color){
    const path=curve.getPoints(steps);
    paths.push(path);
    for(let j=0;j<steps;j++){
      xyz.push(...path[j].toArray(),...path[j+1].toArray());
      const color=ca.clone().lerp(cb,j/steps);
      rgb.push(...color.toArray(),...color.toArray());
    }
  }
  const lanes=paths.length;
  const geo=new T.BufferGeometry();
  geo.setAttribute('position',new T.Float32BufferAttribute(xyz,3));
  geo.setAttribute('color',new T.Float32BufferAttribute(rgb,3));
  const beam=new T.LineBasicMaterial({vertexColors:true,transparent:true,opacity:links ? .68 : .17,
    depthWrite:false,blending:links ? T.NormalBlending : T.AdditiveBlending});
  group.add(new T.LineSegments(geo,beam));
  const sparks=new T.BufferGeometry();
  const coords=new T.Float32BufferAttribute(new Float32Array(Math.min(budget,lanes)*3),3);
  sparks.setAttribute('position',coords);
  const light=new T.PointsMaterial({size:links ? 3 : 1.85,color:0xdbf8ff,opacity:.85,transparent:true,depthWrite:false});
  const points=new T.Points(sparks,light);
  points.frustumCulled=false;
  group.add(points);
  const glow=new T.TextureLoader().load('data:image/svg+xml,'+encodeURIComponent(
    '<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128"><radialGradient id="a"><stop stop-color="white"/><stop offset=".13" stop-color="white" stop-opacity=".85"/><stop offset="1" stop-color="white" stop-opacity="0"/></radialGradient><circle cx="64" cy="64" r="64" fill="url(#a)"/></svg>'));
  const halos=(links ? [] : [-1,1]).map(side=>{
    const mat=new T.SpriteMaterial({map:glow,color:side<0?0xbffff7:0xffedc2,blending:T.AdditiveBlending,depthWrite:false});
    const halo=new T.Sprite(mat);
    halo.position.x=7.5*side;
    halo.scale.setScalar(.34);
    group.add(halo);
    return mat;
  });
  // Interpolate wire vertices between moving sheets, keeping the endpoints fixed.
  const positions=geo.getAttribute('position');
  const samples=paths.map(path=>path.map(point=>{
    let lo=0, hi=nodes.length-1;
    while(hi-lo>1){
      const mid=(lo+hi)>>1;
      if(nodes[mid].x<point.x)lo=mid;
      else hi=mid;
    }
    return {lo,hi,t:(point.x-nodes[lo].x)/(nodes[hi].x-nodes[lo].x)};
  }));
  const point=new T.Vector3();
  return {group,warp(xs:number[]){
    if(facets.length && links){
      const progress=slots.length>1 ? (xs[1]-xs[0])/(slots[1].x-slots[0].x) : 1;
      hierarchyMat.opacity=.65*Math.min(1,Math.max(0,progress));
    }
    const anchors=[-7.5,...xs,7.5];
    let cursor=0;
    paths.forEach((path,i)=>{
      path.forEach((p,j)=>{
        const {lo,hi,t}=samples[i][j];
        p.x=T.MathUtils.lerp(anchors[lo],anchors[hi],t);
        if(j>0)positions.setX(cursor++,p.x);
        if(j<steps)positions.setX(cursor++,p.x);
      });
    });
    positions.needsUpdate=true;
  },update(time:number){
    for(let i=0;i<coords.count;i++){
      const path=paths[Math.floor(i*lanes/coords.count)];
      const u=((i*.618034+time*(.00019+.000014*(i%9)))%1)*steps;
      const j=Math.floor(u);
      point.lerpVectors(path[j],path[j+1],u-j);
      coords.setXYZ(i,point.x,point.y,point.z);
    }
    coords.needsUpdate=true;
  },dispose(){
    [hierarchyGeo,hierarchyMat,geo,beam,sparks,light,glow,...halos].forEach(item=>item.dispose());
  }};
}
