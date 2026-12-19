import {api, make, link, route, pane, pretty, fold, control, count} from "./investigation-ui.js";
import {kindColor} from "./record-links.js";

const svgNS = "http://www.w3.org/2000/svg";
const number = new Intl.NumberFormat();

function svg(tag, attributes) {
  const element = document.createElementNS(svgNS, tag);
  for (const [key,value] of Object.entries(attributes)) element.setAttribute(key, value);
  return element;
}

function excerpt(text, limit) {
  const line = String(text || "").replace(/\s+/g," ").trim();
  return line.length > limit ? line.slice(0,limit-1) + "…" : line;
}

function nodeName(node) {
  if(node.kind==="Entity" && node.preview) return node.preview;
  const kind=node.subtype && node.subtype!=="NoSubtype" ? node.subtype : node.kind;
  return pretty(kind || "Record").replace(/([a-z])([A-Z])/g,"$1 $2");
}

function datum(term,value) {
  const block = make("div");
  block.append(make("dt",term),make("dd",value));
  return block;
}

// Each neighborhood keeps source and destination IDs. Expanding one knoxel
// adds only its direct references and keeps every previously visible branch.
class RelationExplorer {
  constructor(root, params, signal) {
    this.signal = signal;
    this.params = params;
    this.rootID = Number(params.get("record") || 0);
    this.selected = this.rootID;
    this.pages = new Map();
    this.limits = new Map();
    this.hiddenFields = new Set();
    this.hiddenKinds = new Set();
    this.scale = 1;
    this.camera = {x:0, y:0};
    this.version = 0;
    this.busy = 0;
    this.graph = {nodes:new Map(), edges:[]};
    this.split = make("div",null,"split-view rel-split");
    root.replaceChildren(this.split);
    this.controls = pane(this.split,"Explore relations");
    this.center = pane(this.split,"Reference graph");
    this.properties = pane(this.split,"Selected knoxel");
    this.filters = make("div");
    this.feedback = make("p",null,"rel-status");
    this.feedback.setAttribute("role","status");
    this.controls.append(this.searchForm(),this.filters);
    this.chart = svg("svg", {class:"rel-canvas", tabindex:0, role:"group",
      "aria-label":"Directed record references. Arrow keys pan, plus and minus zoom, Home fits graph."});
    this.graphLabel = make("p",null,"rel-status");
    this.center.append(this.toolbar(),this.chart,this.graphLabel,this.feedback);
    this.progress = make("progress");
    this.progress.setAttribute("aria-label","Loading record relations");
    this.progress.hidden = true;
    this.center.insertBefore(this.progress,this.chart);
    this.bindPan();
    this.resize = new ResizeObserver(()=>this.cameraView());
    this.resize.observe(this.chart);
    signal.addEventListener("abort",()=>this.resize.disconnect(),{once:true});
  }

  async load(id) {
    return api("api/relations/graph", {
      record:id, limit:this.limits.get(id)||4, exclude_fields:[...this.hiddenFields].join(","),
      exclude_kinds:[...this.hiddenKinds].join(",")
    },this.signal);
  }

  async waiting(work) {
    this.busy++;
    this.progress.hidden = false;
    this.chart.setAttribute("aria-busy","true");
    try { return await work(); }
    finally {
      this.busy--;
      if (!this.busy) { this.progress.hidden=true; this.chart.removeAttribute("aria-busy"); }
    }
  }

  async open() {
    this.feedback.textContent = "Reading this ghost’s stored references…";
    let data;
    try { data = await this.waiting(()=>this.load(this.rootID)); }
    catch(error) {
      if(error.name==="AbortError") return;
      this.chart.setAttribute("hidden","");
      this.feedback.replaceChildren(make("p",error.message));
      if(this.rootID) this.feedback.append(link("Open the ghost’s graph","relations",{}));
      return;
    }
    if (this.signal.aborted) return;
    if (!data.focus) {
      this.feedback.textContent = "This ghost has no recorded knoxels yet.";
      this.chart.setAttribute("hidden","");
      return;
    }
    this.rootID = data.focus.record_id;
    this.selected = this.rootID;
    this.pages.set(this.rootID,data);
    this.feedback.textContent = "";
    this.redraw(true);
  }

  report(text) {
    this.feedback.textContent = text;
  }

  button(text, work, cls) {
    return control(text,work,error=>this.report(error),cls);
  }

  searchForm() {
    const form=make("form",null,"rel-search");
    const input=make("input"); input.type="search"; input.placeholder="Text or knoxel ID"; input.required=true;
    input.setAttribute("aria-label","Find a starting knoxel");
    const submit=make("button","Find"); submit.type="submit";
    const group=make("div",null,"toolbar"); group.append(input,submit);
    const results=make("div",null,"rel-results"); results.setAttribute("aria-live","polite");
    form.append(group,results);
    let revision=0;
    form.onsubmit=async event=>{
      event.preventDefault();
      const request=++revision, needle=input.value.trim();
      if (!needle) return;
      if (/^#?[1-9]\d*$/.test(needle)) { location.hash=route("relations",{record:needle.replace("#","")}); return; }
      results.replaceChildren(make("small","Searching knoxels…")); submit.disabled=true;
      try {
        const found=await api("api/records",{text:needle,limit:10},this.signal);
        if (request!==revision||this.signal.aborted) return;
        results.replaceChildren(make("small",found.total ? `Showing ${found.items.length} of ${number.format(found.total)} matches` : "No matching knoxels."));
        for(const row of found.items) {
          const item=link("","relations",{record:row.record_id});
          item.append(make("strong",nodeName(row)+" · #"+row.record_id),make("small",excerpt(row.preview,80)));
          results.append(item);
        }
      } catch (error) {
        if (error.name!=="AbortError") results.replaceChildren(make("small",error.message));
      } finally {submit.disabled=false;}
    };
    return form;
  }

  toolbar() {
    const tools=make("div",null,"toolbar rel-tools");
    const zoomOut=this.button("−",()=>this.zoom(0.8)); zoomOut.setAttribute("aria-label","Zoom out");
    const zoomIn=this.button("+",()=>this.zoom(1.25)); zoomIn.setAttribute("aria-label","Zoom in");
    this.zoomLabel=make("output","100%");
    tools.append(zoomOut,this.zoomLabel,zoomIn,this.button("Fit graph",()=>this.fit()),
      this.button("Reset branches",async()=>{
        for(const id of this.pages.keys()) if (id!==this.rootID) this.pages.delete(id);
        this.selected=this.rootID; this.redraw(true);
      }));
    return tools;
  }

  bindPan() {
    let drag;
    this.chart.onpointerdown=event=>{
      if (event.button!==0 || event.target.closest("[data-record],[data-edge]")) return;
      drag={x:event.clientX,y:event.clientY,camera:{...this.camera}};
      this.chart.setPointerCapture(event.pointerId);
      this.chart.classList.add("panning");
    };
    this.chart.onpointermove=event=>{
      if (!drag) return;
      this.camera.x=drag.camera.x-(event.clientX-drag.x)/this.scale;
      this.camera.y=drag.camera.y-(event.clientY-drag.y)/this.scale;
      this.cameraView();
    };
    this.chart.onlostpointercapture=()=>{drag=null;this.chart.classList.remove("panning");};
    this.chart.addEventListener("wheel",event=>{
      if (!event.ctrlKey && !event.metaKey) return;
      event.preventDefault(); this.zoom(event.deltaY<0?1.12:1/1.12);
    },{passive:false});
    this.chart.onkeydown=event=>{
      if (event.target!==this.chart) return;
      const step=40/this.scale;
      switch(event.key) {
        case "ArrowLeft": this.camera.x-=step; break;
        case "ArrowRight": this.camera.x+=step; break;
        case "ArrowUp": this.camera.y-=step; break;
        case "ArrowDown": this.camera.y+=step; break;
        case "=": case "+": this.zoom(1.2); break;
        case "-": this.zoom(1/1.2); break;
        case "Home": this.fit(); break;
        default: return;
      }
      event.preventDefault(); this.cameraView();
    };
  }

  cameraView() {
    const width=this.chart.clientWidth, height=this.chart.clientHeight;
    if (width<1 || height<1) return;
    this.chart.setAttribute("viewBox", [this.camera.x-width/(2*this.scale),this.camera.y-height/(2*this.scale),
      width/this.scale,height/this.scale].join(" "));
    this.zoomLabel.textContent=Math.round(100*this.scale)+"%";
  }

  fit() {
    if (!this.graph.nodes.size) return;
    const points=[...this.graph.nodes.values()];
    const xs=points.map(n=>n.x), ys=points.map(n=>n.y);
    const left=Math.min(...xs)-104,right=Math.max(...xs)+104;
    const top=Math.min(...ys)-44,bottom=Math.max(...ys)+44;
    this.camera={x:(left+right)/2,y:(top+bottom)/2};
    this.scale=Math.max(0.18,Math.min(1.15,this.chart.clientWidth/(right-left),this.chart.clientHeight/(bottom-top)));
    this.cameraView();
  }

  zoom(factor) {
    this.scale=Math.min(3,Math.max(0.18,this.scale*factor));
    this.cameraView();
  }

  layout() {
    const nodes=new Map();
    const edges=new Map();
    const visit=(id,level,row)=>{
      if (!nodes.has(id)) nodes.set(id,{...row,level});
    };
    const root=this.pages.get(this.rootID);
    visit(this.rootID,0,root.focus);
    // Breadth-first traversal drops disconnected branches when their bridge is filtered out.
    const todo=[this.rootID],seen=new Set(todo);
    for(let i=0;i<todo.length;i++) {
      const id=todo[i],page=this.pages.get(id);
      if(!page) continue;
      const labels=new Map(page.nodes.map(row=>[row.record_id,row]));
      for (const edge of page.edges) {
        const outbound=edge.source_id===id, next=outbound?edge.target_id:edge.source_id;
        const label=labels.get(next);
        if (this.hiddenFields.has(edge.field)||this.hiddenKinds.has(label.kind)) continue;
        visit(next,nodes.get(id).level+(outbound?1:-1),label);
        const key=edge.source_id+":"+edge.target_id;
        if (!edges.has(key)) edges.set(key,{from:edge.source_id,to:edge.target_id,fields:new Set()});
        edges.get(key).fields.add(edge.field);
        if (!seen.has(next)) {seen.add(next);todo.push(next);}
      }
    }
    const columns=new Map();
    for(const node of nodes.values()) {
      if (!columns.has(node.level)) columns.set(node.level,[]);
      columns.get(node.level).push(node);
    }
    for(const [level,column] of columns) {
      column.forEach((node,i)=>{node.x=level*355; node.y=(i-(column.length-1)/2)*84;});
    }
    return {nodes,edges:[...edges.values()]};
  }

  drawGraph() {
    this.chart.replaceChildren();
    const defs=svg("defs",{}), marker=svg("marker",{id:"rel-arrow",viewBox:"0 0 8 8",refX:7,refY:4,
      markerWidth:6,markerHeight:6,orient:"auto-start-reverse"});
    marker.append(svg("path",{d:"M0 0 L8 4 L0 8 z",fill:"#687f94"})); defs.append(marker); this.chart.append(defs);
    for(const edge of this.graph.edges) {
      const a=this.graph.nodes.get(edge.from), b=this.graph.nodes.get(edge.to);
      const sign=a.x<=b.x?1:-1;
      const x1=a.x+sign*86,x2=b.x-sign*86, mid=(x1+x2)/2;
      const self=edge.from===edge.to;
      const curve=self ? `M ${a.x+42} ${a.y-24} c 15 -38 -98 -38 -84 0` :
        `M ${x1} ${a.y} C ${mid} ${a.y}, ${mid} ${b.y}, ${x2} ${b.y}`;
      const group=svg("g",{"data-edge":edge.from+"-"+edge.to,class:"rel-edge",tabindex:0,role:"button"});
      const title=[...edge.fields].join(", ");
      group.setAttribute("aria-label",`Knoxel ${edge.from} refers to ${edge.to} through ${title}`);
      group.append(svg("path",{d:curve,class:"rel-hit"}), svg("path",{d:curve,class:"rel-line","marker-end":"url(#rel-arrow)"}));
      const t=svg("title",{}); t.textContent=title; group.append(t);
      if (this.graph.edges.length<=10) {
        const label=svg("text",{x:self?a.x:mid,y:self?a.y-41:(a.y+b.y)/2-5,"text-anchor":"middle"});
        label.textContent=excerpt([...edge.fields].map(pretty).join(", "),22); group.append(label);
      }
      const select=()=>this.showEdge(edge);
      group.onclick=select; group.onkeydown=e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();select();}};
      this.chart.append(group);
    }
    for(const node of this.graph.nodes.values()) {
      const selected=node.record_id===this.selected;
      const g=svg("g",{transform:`translate(${node.x},${node.y})`,"data-record":node.record_id,
        class:"rel-node"+(node.record_id===this.rootID?" rel-origin":"")+(selected?" rel-selected":""),
        role:"button",tabindex:0,"aria-pressed":String(selected),"aria-label":`${nodeName(node)}, knoxel ${node.record_id}`});
      g.append(svg("rect",{x:-85,y:-24,width:170,height:48,rx:5}));
      const dot=svg("circle",{cx:-73,cy:-8,r:4.2,fill:kindColor(node.kind),"data-knoxel-marker":node.record_id,
        stroke:selected?"white":"none","stroke-width":1.2});
      const title=svg("text",{x:-64,y:-4,class:"rel-kind"}); title.textContent=excerpt(nodeName(node),16)+" · "+node.record_id;
      const caption=svg("text",{x:-74,y:14}); caption.textContent=node.kind==="Entity" ? node.kind : excerpt(node.preview||node.kind,24);
      const tip=svg("title",{}); tip.textContent=node.preview;
      g.append(dot,title,caption,tip);
      const select=()=>{this.selected=node.record_id;this.drawGraph();this.showNode(node);};
      g.onclick=select;
      g.onkeydown=e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();select();this.chart.querySelector(`[data-record="${node.record_id}"]`)?.focus();}};
      g.ondblclick=()=>this.expand(node.record_id,false).catch(err=>this.report(err.message));
      this.chart.append(g);
    }
    this.cameraView();
  }

  redraw(fit) {
    this.graph=this.layout();
    if(!this.graph.nodes.has(this.selected)) this.selected=this.rootID;
    this.drawGraph();
    this.drawFilters();
    this.showNode(this.graph.nodes.get(this.selected));
    this.graphLabel.textContent=`${number.format(this.graph.nodes.size)} knoxels · ${number.format(this.graph.edges.length)} directed connections · arrows point to referenced knoxels`;
    if(fit) this.fit();
  }

  drawFilters() {
    this.filters.replaceChildren();
    for(const [label,key,hidden] of [["Reference fields","fields",this.hiddenFields],["Neighbor types","kinds",this.hiddenKinds]]) {
      const names=new Set(hidden);
      for(const page of this.pages.values()) for(const row of page[key]) names.add(row.name);
      const options=make("div",null,"rel-checks");
      for(const name of [...names].sort()) {
        const tag=make("label"), box=make("input"); box.type="checkbox"; box.checked=!hidden.has(name);
        tag.append(box);
        if(key==="kinds") {
          const swatch=svg("svg",{width:9,height:9,viewBox:"0 0 9 9","aria-hidden":"true"});
          swatch.append(svg("circle",{cx:4.5,cy:4.5,r:4,fill:kindColor(name)}));tag.append(swatch);
        }
        tag.append(make("span",key==="fields"?pretty(name):name)); options.append(tag);
        box.onchange=async()=>{
          if(box.checked) hidden.delete(name); else hidden.add(name);
          const change=++this.version;
          try {
            const ids=[...this.pages.keys()];
            const refreshed=await this.waiting(()=>Promise.all(ids.map(id=>this.load(id))));
            if(change!==this.version||this.signal.aborted) return;
            refreshed.forEach((data,i)=>this.pages.set(ids[i],data));
            this.redraw(false);
          } catch(error) {if(error.name!=="AbortError")this.report(error.message);}
        };
      }
      if(!names.size) options.append(make("p","No references in this neighborhood.","rel-status"));
      this.filters.append(fold(label,options,true));
    }
  }

  async expand(id,more) {
    const revision=++this.version;
    if(more) this.limits.set(id,Math.min(200,(this.limits.get(id)||4)+8));
    const data=await this.waiting(()=>this.load(id));
    if(this.signal.aborted||revision!==this.version) return;
    this.pages.set(id,data); this.selected=id;
    this.redraw(true);
  }

  showNode(node) {
    if(!node) return;
    const id=node.record_id, page=this.pages.get(id);
    const heading=make("h2","Selected knoxel","panel-heading");
    const title=make("h3",nodeName(node)+" · #"+id), meta=make("dl",null,"rel-facts");
    meta.append(datum("Record type",node.kind));
    if(node.tick_id>0) meta.append(datum("Cycle",String(node.tick_id)));
    if(page) meta.append(datum("Incoming",count(page.incoming)),datum("Outgoing",count(page.outgoing)));
    const body=make("p",page?.content || node.preview || "This record has no text.","rel-body");
    this.properties.replaceChildren(heading,title,meta);
    if(!node.in_checkpoint) {
      this.properties.append(make("p","This ghost has no stored contents for this record ID.","rel-status"));
      return;
    }
    const actions=make("div",null,"toolbar");
    if(!page) actions.append(this.button("Expand references",()=>this.expand(id,false),"primary"));
    if(page) {
      const shown=page.edges.length, total=page.incoming+page.outgoing;
      this.properties.append(make("p",`${count(shown)} of ${count(total)} matching references loaded.`,"rel-status"));
      if(shown<total && (this.limits.get(id)||4)<200) actions.append(this.button("Load more",()=>this.expand(id,true)));
    }
    if(id!==this.rootID) actions.append(link("Focus graph here","relations",{record:id}));
    const record=make("a","Open record"); record.href="#/record/"+id; actions.append(record);
    this.properties.append(actions,body);
  }

  showEdge(edge) {
    this.properties.replaceChildren(make("h2","Selected reference","panel-heading"));
    const source=this.graph.nodes.get(edge.from), target=this.graph.nodes.get(edge.to);
    for(const [label,node] of [["Source knoxel",source],["Referenced knoxel",target]]) {
      this.properties.append(make("h3",label),this.button(nodeName(node)+" · #"+node.record_id,()=>{
        this.selected=node.record_id;this.drawGraph();this.showNode(node);
      }),make("p",node.preview,"rel-body"));
    }
    this.properties.append(make("h3","Reference fields"),make("p",[...edge.fields].join(", "),"rel-body"));
  }
}

export async function renderRelations(root,params,signal) {
  const explorer=new RelationExplorer(root,params,signal);
  await explorer.open();
}
