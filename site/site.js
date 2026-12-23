const $=s=>document.querySelector(s);
function stars(){const c=$('#stars'),x=c.getContext('2d');let w,h,pts=[];const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;function size(){w=c.width=innerWidth*devicePixelRatio;h=c.height=innerHeight*devicePixelRatio;pts=Array.from({length:150},()=>({x:(Math.random()-.5)*w,y:(Math.random()-.5)*h,z:Math.random()*.9+.1}))}size();addEventListener('resize',size);function frame(){x.clearRect(0,0,w,h);for(const p of pts){if(!reduced)p.z*=.992;if(p.z<.05){p.x=(Math.random()-.5)*w;p.y=(Math.random()-.5)*h;p.z=1}const sx=w/2+p.x/p.z,sy=h/2+p.y/p.z,px=w/2+p.x/(p.z*1.035),py=h/2+p.y/(p.z*1.035);if(sx>0&&sx<w&&sy>0&&sy<h){const alpha=(1-p.z)*.32;x.strokeStyle=`rgba(17,17,17,${alpha})`;x.lineWidth=Math.max(1,(1-p.z)*1.8*devicePixelRatio);x.beginPath();x.moveTo(px,py);x.lineTo(sx,sy);x.stroke()}}if(!reduced)requestAnimationFrame(frame)}frame()}
stars();
function fmt(n,d=2){return n>=1000?n.toLocaleString(undefined,{maximumFractionDigits:0}):Number(n).toFixed(d)}
function draw(canvas,rows,key,label,color){const ctx=canvas.getContext('2d'),cssWidth=canvas.clientWidth,cssHeight=canvas.clientHeight,dpr=devicePixelRatio,w=canvas.width=cssWidth*dpr,h=canvas.height=cssHeight*dpr,compact=cssWidth<420,p=(compact?30:44)*dpr;ctx.clearRect(0,0,w,h);if(!rows.length){ctx.fillStyle='#5f5d58';ctx.fillText('No data yet — run the reproduction commands.',20,30);return}const xs=rows.map(r=>r.count),ys=rows.map(r=>r[key]);const xmax=Math.max(...xs),ymax=Math.max(...ys)*1.15||1;ctx.strokeStyle='#CFCDC6';ctx.lineWidth=1;for(let i=0;i<5;i++){const y=p+(h-2*p)*i/4;ctx.beginPath();ctx.moveTo(p,y);ctx.lineTo(w-p/2,y);ctx.stroke()}ctx.strokeStyle=color;ctx.lineWidth=(compact?2.4:3)*dpr;ctx.beginPath();rows.forEach((r,i)=>{const x=p+(w-1.6*p)*(Math.log10(r.count)/Math.log10(xmax)||0),y=h-p-(h-2*p)*r[key]/ymax;if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y)});ctx.stroke();ctx.font=`${(compact?10:12)*dpr}px system-ui`;rows.forEach(r=>{const x=p+(w-1.6*p)*(Math.log10(r.count)/Math.log10(xmax)||0),y=h-p-(h-2*p)*r[key]/ymax;ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,(compact?3.2:4)*dpr,0,7);ctx.fill();if((compact?[1,100,100000]:[1,10,100,1000,10000,100000]).includes(r.count)){const text=String(r.count),half=ctx.measureText(text).width/2,labelX=Math.max(p+half,Math.min(w-p/2-half,x));ctx.fillStyle='#5f5d58';ctx.textAlign='center';ctx.fillText(text,labelX,h-p+18*dpr);ctx.textAlign='start'}});ctx.fillStyle='#111111';ctx.fillText(label,p,(compact?20:24)*dpr)}
const files={small:'data/media-gym-small.json',large:'data/media-gym-large.json',huge:'data/media-gym-huge.json'};const cache={};
async function load(size){if(cache[size])return cache[size];const extra=size==='small'?['data/media-gym-scale10k.json','data/media-gym-scale100k.json']:size==='large'?['data/media-gym-large1k.json']:[];const main=await fetch(files[size]).then(r=>r.ok?r.json():null).catch(()=>null);for(const file of extra){const add=await fetch(file).then(r=>r.ok?r.json():null).catch(()=>null);for(const added of add?.cases||[]){const target=main?.cases?.find(c=>c.mode===added.mode&&!c.error);if(target&&!added.error)target.results.push(...added.results)}}cache[size]=main;return main}
function resultFor(data,mode){return data?.cases?.find(c=>c.mode===mode&&!c.error)}
async function renderBench(){const size=$('#sizeSelect').value,mode=$('#modeSelect').value,data=await load(size),entry=resultFor(data,mode),rows=entry?.results||[];const last=rows[rows.length-1]||{};const peak=rows.reduce((a,r)=>Math.max(a,r.median_heap_peak_bytes||0),0);const best=rows.reduce((a,r)=>Math.max(a,r.calls_per_second||0),0);$('#headlineMetrics').innerHTML=[['calls tested',fmt(last.calls||0,0)],['best throughput',`${fmt(best)} calls/s`],['media throughput',`${fmt(last.media_mib_per_second||0)} MiB/s`],['peak heap',`${fmt(peak/2**20)} MiB`]].map(x=>`<div class="metric"><strong>${x[1]}</strong><span>${x[0]} — ${mode}/${size}</span></div>`).join('');draw($('#throughputChart'),rows,'calls_per_second','calls / second (log scale count)','#0A84FF');draw($('#memoryChart'),rows.map(r=>({...r,mib:(r.median_heap_peak_bytes||0)/2**20})),'mib','peak heap MiB','#111111');let cmp='';if(size==='small'&&mode==='vision'){const d=await fetch('data/dspy-gym-small.json').then(r=>r.ok?r.json():null).catch(()=>null);const common=rows.filter(z=>d?.results?.some(q=>q.count===z.count)).at(-1);if(common){const q=d.results.find(q=>q.count===common.count);cmp=`At ${common.count} concurrent small-image calls: DSZig ${fmt(common.calls_per_second)} calls/s versus DSPy ${fmt(q.calls_per_second)} calls/s (${fmt(common.calls_per_second/q.calls_per_second)}×), with ${fmt(q.median_heap_peak_bytes/common.median_heap_peak_bytes)}× less peak memory in DSZig.`}}$('#dspyCompare').textContent=cmp;$('#rawData').textContent=entry?JSON.stringify(entry,null,2):'No published result for this combination yet.'}
let benchWidth=innerWidth,benchResizeTimer;addEventListener('resize',()=>{if(innerWidth===benchWidth)return;benchWidth=innerWidth;clearTimeout(benchResizeTimer);benchResizeTimer=setTimeout(renderBench,120)});$('#sizeSelect').addEventListener('change',renderBench);$('#modeSelect').addEventListener('change',renderBench);for(const d of document.querySelectorAll('.details'))d.addEventListener('toggle',()=>{if(d.open&&d.querySelector('.chart'))renderBench()});renderBench();
function releaseBenchmark(r){const b=r.benchmark;if(!b)return'';const rows=[];for(const [key,label] of [['small_vision','small vision'],['large_mixed','large mixed'],['huge_mixed','huge mixed']]){const v=b[key];if(v)rows.push(`<tr><td>${label}</td><td>${fmt(v.calls_per_second)} calls/s</td><td>${fmt(v.media_mib_per_second)} MiB/s</td><td>${fmt(v.peak_heap_mib)} MiB heap</td><td>${v.count}</td></tr>`)}const c=r.compatibility?Object.entries(r.compatibility).map(([k,v])=>`<tr><td>compatibility</td><td colspan="4">${k}: ${v}</td></tr>`).join(''):'';return `<h4>Release benchmark</h4><div class="table-wrap" tabindex="0"><table><thead><tr><th>pipeline</th><th>throughput</th><th>media rate</th><th>memory</th><th>count</th></tr></thead><tbody>${rows.join('')}${c}</tbody></table></div>`}
async function releases(){
  let rels;try{rels=await (await fetch('data/releases.json')).json()}catch{rels=[]}
  const list=$('#releaseList'),detail=$('#releaseDetail');
  if(!list||!detail)return;
  if(!rels.length){detail.textContent='Release metadata unavailable.';return}
  const render=r=>`<h3>${r.name}</h3><span class="status">${r.conformance}</span><dl><dt>DSPy target</dt><dd>${r.dspy}</dd><dt>Tests</dt><dd>${r.tests}</dd><dt>Performance</dt><dd>${r.performance}</dd><dt>Regression</dt><dd>${r.regression}</dd><dt>Reproduce</dt><dd><code>${r.reproduce}</code></dd></dl>${releaseBenchmark(r)}<p><a href="${r.url}">View release on GitHub</a></p>`;
  // First view: the current release only. History folds open per release.
  detail.innerHTML=render(rels[0]);
  if(rels.length>1){
    const wrap=document.createElement('div');
    wrap.className='release-history';
    wrap.innerHTML='<p class="release-history-title">Earlier releases — open one to inspect it</p>';
    for(const r of rels.slice(1)){
      const d=document.createElement('details');
      d.className='release-history-item';
      d.innerHTML=`<summary><strong>${esc(r.name)}</strong><span class="note">${esc(r.date||'')}</span></summary><div class="release-history-body">${render(r)}</div>`;
      wrap.appendChild(d);
    }
    list.remove();
    detail.after(wrap);
  } else list.remove();
}
releases();

async function wireReference(){const el=$('#wireReference');if(!el)return;const d=await fetch('data/dspy-media-reference.json').then(r=>r.ok?r.json():null).catch(()=>null);if(!d?.media)return;const rows=d.media.map(r=>`<tr><td>${fmt(r.bytes/2**20,0)} MiB</td><td>${r.wire_sha256.dspy.length===1&&r.wire_sha256.dspy[0]===r.wire_sha256.dszig[0]?'exact match':'differs'}</td><td>${fmt(r.dspy.median_heap_peak_bytes/r.dszig.median_heap_peak_bytes)}× less</td><td>${fmt(r.dspy.median_seconds/r.dszig.median_seconds)}× faster</td></tr>`).join('');el.innerHTML=`<h3>Single-image wire equivalence</h3><div class="table-wrap" tabindex="0"><table><thead><tr><th>image</th><th>request body</th><th>DSZig heap</th><th>DSZig time</th></tr></thead><tbody>${rows}</tbody></table></div>`}
wireReference();

function esc(value){return String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
async function compatibility(){
  const body=$('#compatRows'),summary=$('#compatSummary'),search=$('#compatSearch'),filter=$('#compatFilter'),categoryFilter=$('#compatCategory');
  if(!body||!summary||!search||!filter||!categoryFilter)return;
  const repo='https://github.com/SamuelLHuber/dszig';
  const data=await fetch('data/features.json').then(r=>r.ok?r.json():null).catch(()=>null);
  if(!data?.features){body.innerHTML='<tr><td colspan="3" class="compat-empty">Compatibility metadata unavailable.</td></tr>';return}
  const panel=$('#compatibility');
  // --- Always-visible legend -------------------------------------------------
  const legend=document.createElement('div');
  legend.className='compat-legend';
  legend.innerHTML=`<p class="compat-legend-title">How to read this matrix</p>
    <div class="compat-legend-row"><span class="compat-chip native">compatible</span><span>Works like DSPy — proven against real DSPy 3.5.0 output, not just type-checked.</span></div>
    <div class="compat-legend-row"><span class="compat-chip partial">partial</span><span>Works, but with documented limits — open the row to see exactly what differs before you rely on it.</span></div>
    <div class="compat-legend-row"><span class="compat-chip missing">missing</span><span>Not available in DSZig.</span></div>
    <div class="compat-legend-row"><span class="compat-chip improved">improved *</span><span>Better than DSPy itself — open the row for what changes in the API, what the benefit is, and the proof.</span></div>`;
  summary.before(legend);
  const categories=data.categories?.length?data.categories:[...new Set(data.features.map(r=>r.category).filter(Boolean))];
  for(const category of categories){
    const option=document.createElement('option');
    option.value=category;
    option.textContent=category;
    categoryFilter.appendChild(option);
  }
  const rows=data.features;
  for(const r of rows)r.dszig=Array.isArray(r.dszig)?r.dszig:(r.dszig?[r.dszig]:[]);
  const improvedCount=data.counts.improved??rows.filter(r=>r.improvement).length;
  summary.innerHTML=[['native','compatible'],['partial','partial'],['missing','missing']].map(([status,label])=>`<button type="button" class="compat-count ${status}" data-jump="${status}" title="Filter to ${label}">${data.counts[status]||0} ${label}</button>`).join('')+`<button type="button" class="compat-count improved" data-jump="improved" title="Filter to improvements">${improvedCount} improved *</button><span class="compat-count total">${rows.length} tracked DSPy ${esc(data.dspy)} API names</span>`;
  summary.addEventListener('click',event=>{
    const chip=event.target.closest('[data-jump]');
    if(!chip)return;
    filter.value=chip.dataset.jump==='improved'?'improved':chip.dataset.jump;
    categoryFilter.value='all';
    render();
    panel.scrollIntoView({behavior:'smooth',block:'start'});
  });
  const sourceLink=file=>`<a href="${repo}/blob/main/src/${encodeURIComponent(file)}">${esc(file)}</a>`;
  const qualifiedName=r=>`dspy.${esc(r.name).replaceAll('.','.<wbr>')}`;
  const primary=r=>r.dszig.length?sourceLink(r.dszig[0]):`<a href="${repo}#feature-map">README status</a>`;
  const title=r=>({
    native:'Compatible — select for proof evidence and implementation files',
    partial:'Partial compatibility — select for warnings, tracking and tests',
    missing:'Not compatible yet — select for implementation status and tracking'
  }[r.status]);
  const detail=r=>{
    const evidence=r.checks||'No committed DSPy oracle yet.';
    const name=`<strong>dspy.${esc(r.name)}</strong>`;
    const paragraphs={
      native:`<p>${name} — Compatible within the verified interface.</p>${r.warning?`<p><strong>Requirements:</strong> ${esc(r.warning)}</p>`:''}<p><strong>Proof:</strong> ${esc(evidence)}</p>`,
      partial:`<p>${name} — Partial compatibility.</p><p><strong>Watch out:</strong> ${esc(r.warning||'The implemented surface is narrower than DSPy; inspect the linked tracking metadata before relying on it.')}</p><p><strong>Proof:</strong> ${esc(evidence)}</p>`,
      missing:`<p>${name} — Not implemented${r.warning?'':' yet'}.</p>${r.warning?`<p><strong>Why:</strong> ${esc(r.warning)}</p>`:''}`
    }[r.status];
    const improvement=r.improvement?`<div class="improvement-box"><p class="improvement-title"><span class="improved-mark" aria-hidden="true">*</span> Improved over DSPy</p><p><strong>What is better:</strong> ${esc(r.improvement.benefit)}</p><p><strong>What changes for you:</strong> ${esc(r.improvement.api)}</p><p><strong>Proof:</strong> ${esc(r.improvement.evidence)}</p></div>`:'';
    const files=r.dszig.length?`<span><strong>Implementation:</strong> ${r.dszig.map(sourceLink).join(' ')}</span>`:'';
    return `${paragraphs}${improvement}<div class="compat-links">${files}<a href="${repo}/blob/main/tools/dspy_reference/features.json">tracking metadata</a><a href="${repo}#feature-map">README feature map</a><a href="${repo}#compatibility-limits">compatibility limits</a>${r.upstream?`<span class="note">upstream: <code>${esc(r.upstream)}</code></span>`:''}</div>`;
  };
  // Per-category grouping data
  const byCategory=new Map(categories.map(c=>[c,rows.filter(r=>r.category===c)]));
  const priority=['Predict','ChainOfThought','ReAct','LM','Signature','InputField','OutputField','ChatAdapter','JSONAdapter','XMLAdapter','Evaluate','BootstrapFewShot','COPRO','MIPROv2','GEPA','SIMBA','Ensemble','Refine','BestOfN','Parallel','Module','Example','Prediction','Image','Audio','File'];
  const rank=new Map(priority.map((name,index)=>[name,index]));
  for(const list of byCategory.values())list.sort((a,b)=>(rank.get(a.name)??priority.length)-(rank.get(b.name)??priority.length)||a.name.localeCompare(b.name));
  const openState=new Map();
  const icon={native:'✓',partial:'!',missing:'×'};
  const label={native:'compatible',partial:'partial',missing:'missing'};
  const rowHtml=(r,i)=>{
    const improvedMark=r.improvement?`<span class="improved-mark" title="Verified improvement over DSPy — select the status for details" aria-label="verified improvement over DSPy">*</span>`:'';
    return `<tr class="compat-row" id="row-${esc(r.name.replace(/[^A-Za-z0-9]+/g,'-'))}" data-status="${r.status}"><td class="compat-name"><code>${qualifiedName(r)}</code>${improvedMark}</td><td><button type="button" class="compat-badge ${r.status}" title="${esc(title(r))}" aria-expanded="false"><span>${icon[r.status]}</span><span>${label[r.status]}</span></button></td></tr><tr class="compat-detail" hidden><td colspan="2">${detail(r)}</td></tr>`;
  };
  function barHtml(list){
    const n=list.filter(r=>r.status==='native').length,p=list.filter(r=>r.status==='partial').length,m=list.filter(r=>r.status==='missing').length,t=list.length||1;
    const imp=list.filter(r=>r.improvement).length;
    return `<span class="cat-bar" aria-hidden="true"><span class="cat-bar-native" style="width:${n/t*100}%"></span><span class="cat-bar-partial" style="width:${p/t*100}%"></span><span class="cat-bar-missing" style="width:${m/t*100}%"></span></span><span class="cat-counts">${n} compatible${p?` · ${p} partial`:''}${m?` · ${m} missing`:''}${imp?` · ${imp} *`:''}</span>`;
  }
  function render(){
    const q=search.value.trim().toLowerCase(),wanted=filter.value,wantedCategory=categoryFilter.value;
    const filtering=q!==''||wanted!=='all'||wantedCategory!=='all';
    const matches=r=>(wantedCategory==='all'||r.category===wantedCategory)&&(wanted==='all'||(wanted==='improved'?r.improvement:r.status===wanted))&&(!q||[`dspy.${r.name}`,r.name,r.category,r.status,r.upstream,r.checks,r.warning,r.improvement?.api,r.improvement?.benefit,r.improvement?.evidence,...r.dszig].join(' ').toLowerCase().includes(q));
    let totalShown=0;
    let html='';
    for(const [category,list] of byCategory){
      const visible=list.filter(matches);
      if(!visible.length)continue;
      totalShown+=visible.length;
      const open=filtering||openState.get(category)!==false;
      html+=`<section class="compat-cat" data-category="${esc(category)}"><button type="button" class="cat-header" aria-expanded="${open}"><span class="cat-caret">${open?'▾':'▸'}</span><strong>${esc(category)}</strong>${barHtml(list)}</button><div class="cat-body" ${open?'':'hidden'}><div class="table-wrap compat-table-wrap"><table class="compat-table"><thead><tr><th>feature</th><th>status</th></tr></thead><tbody>${visible.map(rowHtml).join('')}</tbody></table></div></div></section>`;
    }
    if(!totalShown){html='<p class="compat-empty">No matching features.</p>'}
    body.innerHTML=html;
    const counter=$('#compatResultCount');
    if(counter)counter.textContent=filtering?`${totalShown} of ${rows.length} shown`:'';
  }
  // events (delegated on the container)
  body.addEventListener('click',event=>{
    const header=event.target.closest('.cat-header');
    if(header){
      const cat=header.closest('.compat-cat');
      const bodyEl=cat.querySelector('.cat-body');
      const open=bodyEl.hidden;
      bodyEl.hidden=!open;
      openState.set(cat.dataset.category,open);
      header.setAttribute('aria-expanded',String(open));
      header.querySelector('.cat-caret').textContent=open?'▾':'▸';
      return;
    }
    const button=event.target.closest('.compat-badge');
    if(!button)return;
    const detail=button.closest('tr')?.nextElementSibling;
    if(!detail?.classList.contains('compat-detail'))return;
    const open=detail.hidden;
    detail.hidden=!open;
    button.setAttribute('aria-expanded',String(open));
  });
  search.addEventListener('input',render);
  filter.addEventListener('change',render);
  categoryFilter.addEventListener('change',render);
  try { render(); } catch(e) { body.innerHTML = '<p class="compat-empty">render error: '+esc(e.message)+' @ '+esc((e.stack||'').split('\n')[1]||'')+'</p>'; }
}
compatibility();

async function docsExamples(){
  const body=$('#docsRows'),summary=$('#docsSummary'),search=$('#docsSearch'),filter=$('#docsFilter'),sectionFilter=$('#docsSection');
  if(!body||!summary||!search||!filter||!sectionFilter)return;
  const repo='https://github.com/SamuelLHuber/dszig';
  const data=await fetch('data/docs-examples.json').then(r=>r.ok?r.json():null).catch(()=>null);
  if(!data?.rows){body.innerHTML='<p class="compat-empty">Docs example metadata unavailable.</p>';return}
  // --- Plain-language legend -------------------------------------------------
  const legend=document.createElement('div');
  legend.className='compat-legend';
  legend.innerHTML=`<p class="compat-legend-title">How to read this map</p>
    <div class="compat-legend-row"><span class="compat-chip native">covered</span><span>Runs in DSZig — there is executable proof for this example.</span></div>
    <div class="compat-legend-row"><span class="compat-chip partial">explained</span><span>Not a gap — setup noise, output illustration, or deliberately deferred (open the row for the exact reason).</span></div>
    <div class="compat-legend-row"><span class="compat-chip missing">uncovered</span><span>A real gap — still needs a verified DSZig example.</span></div>`;
  summary.before(legend);
  const rows=[...data.rows].sort((a,b)=>a.path.localeCompare(b.path)||a.block_index-b.block_index);
  const sections=[...new Set(rows.map(r=>r.path.split('/')[0]))].sort();
  for(const section of sections){const option=document.createElement('option');option.value=section;option.textContent=section;sectionFilter.appendChild(option)}
  // Display buckets: the first view is green/amber/red, the detail keeps the exact upstream status.
  const bucket=status=>({mapped:'covered',represented:'covered',uncovered:'uncovered',deferred:'explained',fragment:'explained',environment:'explained','not-applicable':'explained'})[status]||'explained';
  const exactLabel={mapped:'mapped — executable example',represented:'represented in a larger example',uncovered:'uncovered',deferred:'deferred',fragment:'fragment of a larger example',environment:'environment setup','not-applicable':'not program logic'};
  const title={
    covered:'Covered — open for the executable proof',
    explained:'Explained — open for the exact reason this is not a gap',
    uncovered:'Uncovered — a real gap, open for details'
  };
  const counts={covered:0,explained:0,uncovered:0};
  for(const r of rows)counts[bucket(r.coverage_status)]++;
  summary.innerHTML=[['covered','native'],['explained','partial'],['uncovered','missing']].map(([b,cls])=>`<button type="button" class="compat-count ${cls}" data-jump="${b}" title="Filter to ${b}">${counts[b]} ${b}</button>`).join('')+`<span class="compat-count total">${rows.length} upstream DSPy ${esc(data.dspy)} docs examples</span>`;
  summary.addEventListener('click',event=>{
    const chip=event.target.closest('[data-jump]');
    if(!chip)return;
    filter.value=chip.dataset.jump;
    sectionFilter.value='all';
    render();
  });
  // sync the filter select to buckets
  filter.innerHTML='<option value="all">all</option><option value="covered">covered</option><option value="explained">explained</option><option value="uncovered">uncovered</option>';
  const icon={covered:'✓',explained:'!',uncovered:'×'};
  const badgeClass={covered:'native',explained:'partial',uncovered:'missing'};
  const fileLink=path=>`<a href="${repo}/blob/main/${encodeURIComponent(path).replaceAll('%2F','/')}">${esc(path)}</a>`;
  const detail=r=>{
    const coverage=r.coverage||{};
    const links=[];
    if(coverage.example)links.push(`<span><strong>Example:</strong> ${fileLink(coverage.example)}</span>`);
    if(coverage.test)links.push(`<span><strong>Test:</strong> ${fileLink(coverage.test)}</span>`);
    links.push(`<a href="${r.upstream_url}">upstream DSPy doc</a>`);
    const apis=r.apis?.length?`<p><strong>APIs:</strong> ${r.apis.map(a=>`<code>${esc(a)}</code>`).join(' ')}</p>`:'';
    const note=coverage.note?`<p><strong>Mapping:</strong> ${esc(coverage.note)}</p>`:'';
    return `<p><strong>${esc(r.id)}</strong> — ${esc(r.reason)}</p><p><strong>Exact status:</strong> ${esc(exactLabel[r.coverage_status]||r.coverage_status)}</p>${note}<p><strong>Upstream shape:</strong> ${esc(r.language)} · ${r.lines} lines · sha256 <code>${esc(r.sha256.slice(0,16))}</code></p><p><strong>First line:</strong> <code>${esc(r.first_line||'(empty)')}</code></p>${apis}<div class="compat-links">${links.join('')}</div>`;
  };
  function render(){
    const q=search.value.trim().toLowerCase(),wanted=filter.value,wantedSection=sectionFilter.value;
    const visible=rows.filter(r=>(wantedSection==='all'||r.path.split('/')[0]===wantedSection)&&(wanted==='all'||bucket(r.coverage_status)===wanted)&&(!q||[r.id,r.path,r.first_line,r.reason,r.language,r.coverage_status,...(r.apis||[])].join(' ').toLowerCase().includes(q)));
    if(!visible.length){body.innerHTML='<p class="compat-empty">No matching docs examples.</p>';return}
    let currentPath='',html='';
    visible.forEach((r,i)=>{
      if(r.path!==currentPath){
        currentPath=r.path;
        const shown=visible.filter(x=>x.path===currentPath).length,total=rows.filter(x=>x.path===currentPath).length;
        html+=`<tr class="compat-group"><td colspan="2"><strong>${esc(currentPath)}</strong><span>${shown} of ${total} shown</span></td></tr>`;
      }
      const b=bucket(r.coverage_status);
      html+=`<tr class="compat-row docs-row" data-status="${b}"><td class="compat-name"><code>${esc(r.id)}</code></td><td><button type="button" class="compat-badge ${badgeClass[b]}" title="${esc(title[b])}" aria-expanded="false" aria-controls="docs-detail-${i}"><span>${icon[b]}</span><span>${b}</span></button></td></tr><tr class="compat-detail" id="docs-detail-${i}" hidden><td colspan="2">${detail(r)}</td></tr>`;
    });
    body.innerHTML=`<div class="table-wrap compat-table-wrap"><table class="compat-table docs-table"><thead><tr><th>upstream example</th><th>status</th></tr></thead><tbody>${html}</tbody></table></div>`;
  }
  body.addEventListener('click',event=>{
    const button=event.target.closest('.compat-badge');
    if(!button)return;
    const detail=button.closest('tr')?.nextElementSibling;
    if(!detail?.classList.contains('compat-detail'))return;
    const open=detail.hidden;
    detail.hidden=!open;
    button.setAttribute('aria-expanded',String(open));
  });
  search.addEventListener('input',render);
  filter.addEventListener('change',render);
  sectionFilter.addEventListener('change',render);
  render();
}
docsExamples();
