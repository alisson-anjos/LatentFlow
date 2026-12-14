// Fixed visual span, regardless of how many repeated modules the model registers.
export function layout(count: number, nested: boolean) {
  const overview = !nested && count > 4;
  const inner = count - 2;
  const groups = Math.ceil(inner / 4);
  const position = (i: number) => Math.floor(i / 4) + (i % 4) * .14;
  return Array.from({length: count}, (_, i) => {
    if (!overview) return { x: (i-(count-1)/2)*Math.min(3, 7/Math.max(1,count-1)), h: 1, w: 1 };
    if (!i || i===count-1) return { x: i ? 5.55 : -5.55, h: .8, w: 1.06 };
    const x = groups===1 ? (i-1-(inner-1)/2)*.7 : 6.46*(position(i-1)/position(inner-1)-.5);
    return { x, h: i%4===0 ? 1.025 : 1, w: 1 };
  });
}

// Reserve space for each module's immediate children, in columns of four.
// The inspector retains every child even when the spatial preview is capped.
export function expandedLayout(counts: number[]) {
  const columns = counts.map(n => Math.ceil(Math.min(n,16)/4));
  const units = columns.reduce((total,n) => total + 1 + .85*n, 0);
  const pitch = Math.min(2.4, 8.6/units);
  const width = Math.min(1, pitch/1.35);
  let cursor = -(units-1)*pitch/2;
  const facets: {parent:number; child:number; x:number; y:number; width:number}[] = [];
  const slots = counts.map((n,parent) => {
    const x = cursor;
    cursor += pitch*(1 + columns[parent]*.85);
    for(let child=0;child<Math.min(n,16);child++){
      const column = Math.floor(child/4);
      const rows = Math.min(4,n-column*4);
      facets.push({parent,child,x:x+(column+1)*pitch*.85,
        y:((rows-1)/2-child%4)*.85,width});
    }
    return {x,h:n ? .78 : .61,w:.68*width};
  });
  return {slots,facets};
}
