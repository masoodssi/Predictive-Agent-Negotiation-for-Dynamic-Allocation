PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scheduler Advisor Agents</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1b1d21;--quiet:#5d6168;--rule:#dcdcd8;--acc:#2f6fd0;
--plan:#2f6fd0;--sim:#7a5af0;--ana:#1f9d6b;--cri:#d9682b;--err:#c62828}
@media (prefers-color-scheme:dark){:root{--bg:#131518;--card:#1c1f24;--ink:#e8e8e6;--quiet:#a2a6ad;
--rule:#30343a;--acc:#7fb0ea}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:960px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:24px;margin:0 0 4px}.sub{color:var(--quiet);margin:0 0 18px}
.flow{display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:13px;margin-bottom:18px}
.pill{padding:3px 10px;border-radius:99px;color:#fff;font-weight:600}
textarea{width:100%;min-height:96px;padding:12px;border:1px solid var(--rule);border-radius:8px;
background:var(--card);color:var(--ink);font:inherit}
.row{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0 20px}
button{font:inherit;border:1px solid var(--rule);background:var(--card);color:var(--ink);
border-radius:8px;padding:7px 12px;cursor:pointer}
button.go{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}
button:disabled{opacity:.5;cursor:wait}
.ex{font-size:13px}
.step{background:var(--card);border:1px solid var(--rule);border-left:4px solid var(--c,var(--rule));
border-radius:8px;padding:10px 14px;margin:8px 0}
.step h3{margin:0;font-size:14px;display:flex;gap:8px;align-items:center}
.step .who{color:var(--c);font-weight:700}.step .meta{color:var(--quiet);font-weight:400;font-size:12px}
.step pre{white-space:pre-wrap;font-size:12.5px;margin:8px 0 0;color:var(--quiet)}
table{border-collapse:collapse;width:100%;font-size:13px;margin-top:8px}
th,td{border-bottom:1px solid var(--rule);padding:4px 6px;text-align:right}th:first-child,td:first-child{text-align:left}
.tw{overflow-x:auto}
.final{border:2px solid var(--ana);border-radius:10px;padding:16px;background:var(--card);margin-top:16px}
.final h2{margin:0 0 6px;font-size:19px}.ok{color:var(--ana)}.bad{color:var(--cri)}
ul{margin:6px 0;padding-left:20px}
footer{color:var(--quiet);font-size:12px;margin-top:30px}
</style></head><body><main>
<h1>Scheduler Advisor: a team of agents that runs experiments</h1>
<p class="sub">Describe your container cluster and workload. The agents design simulation experiments, run them on
the PADA multi-agent scheduling simulator (Mesa), and give you a recommendation that a second agent has checked.
The workload is synthetic, so no real data is used.</p>
<div class="flow">
<span class="pill" style="background:var(--plan)">Planner · Sonnet</span>→
<span class="pill" style="background:var(--sim)">run_experiment tool · simulator</span>→
<span class="pill" style="background:var(--ana)">Analyst · Sonnet</span>⇄
<span class="pill" style="background:var(--cri)">Critic · Haiku</span>
</div>
<textarea id="q">We run a 40-node Kubernetes cluster at peak load. Developers guess their CPU/memory requests and usually over-request by a lot. Which scheduling policy will give us the fewest SLA violations, and what does it cost us?</textarea>
<div class="row">
<button class="go" id="go">Run agents</button>
<button class="ex" data-q="Our 20-node cluster runs at about 80% load and requests are fairly accurate. Is it worth switching from Kubernetes default scheduling to PADA?">Normal load, accurate requests</button>
<button class="ex" data-q="We are scaling to 100 nodes. The Contract Net broker sends too many messages. Can Zone Brokers keep SLA quality while cutting control-plane traffic?">100 nodes, message cost</button>
<button class="ex" data-q="Overloaded 20-node cluster (load 1.2), users' requests are moderately wrong. Compare Kubernetes, Swarm and PADA with and without the Predictor Agent.">Overload, predictor</button>
</div>
<div id="log"></div><div id="final"></div>
<footer>LLM calls go through SSI's LiteLLM gateway, and the key stays in server environment variables.
Simulator code and the paper reproduction are in the GitHub repository.</footer>
</main>
<script>
const C={Planner:'var(--plan)',Simulator:'var(--sim)',Analyst:'var(--ana)',Critic:'var(--cri)',System:'var(--err)'};
const M={sla_viol:'SLA viol %',evictions:'Evictions',cpu_util:'CPU util %',resp_p95:'p95 resp s',msgs_per_task:'Msgs/task'};
const $=s=>document.querySelector(s), esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
document.querySelectorAll('.ex').forEach(b=>b.onclick=()=>{$('#q').value=b.dataset.q});
function table(r){let h='<div class="tw"><table><tr><th>policy</th>'+Object.values(M).map(v=>`<th>${v}</th>`).join('')+'</tr>';
 for(const[p,m]of Object.entries(r.results)){h+=`<tr><td>${esc(p)}</td>`+Object.keys(M).map(k=>m[k]?`<td>${m[k].mean} ± ${m[k].ci95}</td>`:'<td>–</td>').join('')+'</tr>'}
 return h+'</table></div>'}
function card(ev){const d=document.createElement('div');d.className='step';d.style.setProperty('--c',C[ev.agent]||'var(--rule)');
 let b=`<h3><span class="who">${esc(ev.agent)}</span>${esc(ev.title)}${ev.model?`<span class="meta">${esc(ev.model)}</span>`:''}</h3>`;
 if(ev.text)b+=`<pre>${esc(ev.text)}</pre>`;
 if(ev.args)b+=`<pre>${esc(JSON.stringify(ev.args,null,1))}</pre>`;
 if(ev.result){const c=ev.result.config;b+=`<pre>load ρ=${c.load} · σ=${c.noise} · ${c.n_nodes} nodes · ${c.seeds} seeds · ${c.horizon_s}s simulated</pre>`+table(ev.result)}
 if(ev.rec)b+=`<pre>${esc(ev.rec.recommended_policy)}: ${esc(ev.rec.headline)}</pre>`;
 if(ev.critique){b+='<ul>'+(ev.critique.checks||[]).map(c=>`<li class="${c.ok?'ok':'bad'}">${c.ok?'✓':'✗'} ${esc(c.claim)} <span class="meta">${esc(c.note)}</span></li>`).join('')+'</ul>';
  if((ev.critique.issues||[]).length)b+='<pre>Issues: '+esc(ev.critique.issues.join(' | '))+'</pre>'}
 d.innerHTML=b;$('#log').appendChild(d);d.scrollIntoView({behavior:'smooth',block:'nearest'})}
function final(ev){const r=ev.rec||{},v=(ev.critique||{}).verdict;
 $('#final').innerHTML=`<div class="final"><h2>Recommended: ${esc(r.recommended_policy)}</h2><p>${esc(r.headline)}</p>
 <b>Evidence</b><ul>${(r.evidence||[]).map(e=>`<li>${esc(e)}</li>`).join('')}</ul>
 <b>Trade-offs</b><ul>${(r.trade_offs||[]).map(e=>`<li>${esc(e)}</li>`).join('')}</ul>
 <p>Confidence: <b>${esc(r.confidence)}</b> · Critic: <b class="${v==='approve'?'ok':'bad'}">${esc(v)}</b></p></div>`}
$('#go').onclick=async()=>{const q=$('#q').value.trim();if(!q)return;$('#go').disabled=true;$('#log').innerHTML='';$('#final').innerHTML='';
 try{const res=await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})});
  const rd=res.body.getReader(),dec=new TextDecoder();let buf='';
  for(;;){const{value,done}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});let i;
   while((i=buf.indexOf('\n'))>=0){const line=buf.slice(0,i);buf=buf.slice(i+1);if(!line.trim())continue;
    const ev=JSON.parse(line);if(ev.kind==='final')final(ev);else card(ev)}}
 }catch(e){card({agent:'System',title:'Request failed: '+e})}finally{$('#go').disabled=false}};
</script></body></html>"""
