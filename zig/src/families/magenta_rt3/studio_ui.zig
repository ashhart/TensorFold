//! Embedded zero-dependency WebAudio Live Jam Studio UI for magenta-rt3-server.
pub const html =
    \\<!doctype html>
    \\<html lang="en">
    \\<head>
    \\<meta charset="utf-8">
    \\<meta name="viewport" content="width=device-width,initial-scale=1">
    \\<title>TensorFold · Magenta RealTime 3 Studio</title>
    \\<style>
    \\:root{--bg:#0b0d12;--card:#131722;--bdr:#242b3d;--fg:#eef2ff;--mut:#8b95b0;--acc:#7c5cff;--acc2:#22d3ee;}
    \\*{box-sizing:border-box;font-family:-apple-system,BlinkMacSystemFont,"Inter",sans-serif}
    \\body{margin:0;background:var(--bg);color:var(--fg);padding:20px;line-height:1.4}
    \\.wrap{max-width:1040px;margin:0 auto;display:grid;gap:14px}
    \\.top{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px}
    \\.brand{display:flex;align-items:center;gap:10px}
    \\.dot{width:11px;height:11px;border-radius:50%;background:#475569;box-shadow:0 0 0 3px #1e293b}
    \\.dot.ready{background:#f59e0b;box-shadow:0 0 10px #f59e0b}
    \\.dot.live{background:#22c55e;box-shadow:0 0 12px #22c55e}
    \\h1{margin:0;font-size:19px;font-weight:700;letter-spacing:-0.01em}
    \\.sub{color:var(--mut);font-size:12px}
    \\.card{background:var(--card);border:1px solid var(--bdr);border-radius:12px;padding:15px}
    \\.grid2{display:grid;grid-template-columns:1.35fr 1fr;gap:14px}
    \\@media(max-width:820px){.grid2{grid-template-columns:1fr}}
    \\.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
    \\button,.btn{background:#1e2436;color:var(--fg);border:1px solid var(--bdr);border-radius:8px;padding:8px 13px;
    \\ cursor:pointer;font-size:13px;font-weight:600;transition:0.12s;display:inline-flex;align-items:center}
    \\button:hover,.btn:hover{border-color:var(--acc)}
    \\button.pri{background:linear-gradient(135deg,var(--acc),#5b3df5);border-color:transparent}
    \\button.rec{background:#dc2626;border-color:transparent}
    \\button.on{background:#0e7490;border-color:var(--acc2)}
    \\button.sm,.btn.sm{padding:5px 9px;font-size:12px}
    \\input[type=text],select{background:#0d1018;color:var(--fg);border:1px solid var(--bdr);border-radius:8px;
    \\ padding:7px 10px;font-size:13px;outline:none}
    \\input[type=text]:focus,select:focus{border-color:var(--acc)}
    \\input[type=range]{accent-color:var(--acc);cursor:pointer}
    \\.lbl{font-size:11px;text-transform:uppercase;letter-spacing:0.06em;color:var(--mut);margin-bottom:8px}
    \\.pitem{display:grid;grid-template-columns:1fr 110px 42px 28px;gap:8px;align-items:center;margin-bottom:8px}
    \\.slgrid{display:grid;grid-template-columns:1fr 1fr;gap:10px 14px}
    \\.sl{display:grid;gap:4px}
    \\.slhead{display:flex;justify-content:space-between;font-size:12px;color:var(--mut)}
    \\.slhead b{color:var(--fg);font-variant-numeric:tabular-nums}
    \\canvas{width:100%;height:92px;background:#090b10;border-radius:8px;border:1px solid var(--bdr);display:block}
    \\.hud{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
    \\.stat{background:#0d1018;border:1px solid var(--bdr);border-radius:8px;padding:9px 11px}
    \\.stat .k{font-size:11px;color:var(--mut);text-transform:uppercase}
    \\.stat .v{font-size:17px;font-weight:700;font-variant-numeric:tabular-nums;margin-top:2px}
    \\.toks{font-family:ui-monospace,SFMono-Regular,monospace;font-size:11px;color:var(--acc2);margin-top:8px;
    \\ overflow-x:auto;white-space:nowrap}
    \\.pills{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
    \\.pill{background:#0d1018;border:1px solid var(--bdr);color:var(--mut);padding:4px 9px;border-radius:99px;
    \\ font-size:11px;cursor:pointer}
    \\.pill:hover{color:var(--fg);border-color:var(--acc)}
    \\</style>
    \\</head>
    \\<body>
    \\<div class="wrap">
    \\ <div class="top">
    \\  <div class="brand">
    \\   <div id="dot" class="dot"></div>
    \\   <div>
    \\    <h1>TensorFold · Magenta RealTime 3</h1>
    \\    <div id="sub" class="sub">Native Metal 2.3B Depthformer + 48 kHz Stereo SpectroStream</div>
    \\   </div>
    \\  </div>
    \\  <div class="row">
    \\   <button id="btnPlay" class="pri">Start Live Jam</button>
    \\   <button id="btnReset">Reset KV</button>
    \\   <button id="btnRec">Record WAV</button>
    \\  </div>
    \\ </div>
    \\
    \\ <div class="card">
    \\  <canvas id="scope" width="980" height="92"></canvas>
    \\  <div class="hud" style="margin-top:10px">
    \\   <div class="stat"><div class="k">Step Latency</div><div id="stMs" class="v">-- ms</div></div>
    \\   <div class="stat"><div class="k">Speed</div><div id="stRt" class="v">-- x RT</div></div>
    \\   <div class="stat"><div class="k">Audio Buffer</div><div id="stBuf" class="v">0 ms</div></div>
    \\   <div class="stat"><div class="k">Frames (25 Hz)</div><div id="stFrm" class="v">0</div></div>
    \\  </div>
    \\  <div id="stToks" class="toks">style tokens: --</div>
    \\ </div>
    \\
    \\ <div class="grid2">
    \\  <div class="card">
    \\   <div class="row" style="justify-content:space-between;margin-bottom:8px">
    \\    <div class="lbl" style="margin:0">Style Prompt Mixer</div>
    \\    <button id="btnAdd" class="sm">+ Add Prompt</button>
    \\   </div>
    \\   <div id="prompts"></div>
    \\   <div class="pills" id="presets"></div>
    \\   <div class="row" style="margin-top:12px;padding-top:10px;border-top:1px solid var(--bdr)">
    \\    <label class="row" style="font-size:12px;color:var(--mut)">
    \\     <input id="chkMapper" type="checkbox" checked> Audio-Space Mapper
    \\    </label>
    \\    <label class="row" style="font-size:12px;color:var(--mut);margin-left:auto">
    \\     Role
    \\     <select id="selRole">
    \\      <option value="masked">Free (masked)</option>
    \\      <option value="bass">Bass</option>
    \\      <option value="drums">Drums</option>
    \\      <option value="other">Other</option>
    \\      <option value="bass+drums">Bass + Drums</option>
    \\      <option value="bass+other">Bass + Other</option>
    \\      <option value="drums+other">Drums + Other</option>
    \\      <option value="bass+drums+other">Full Band</option>
    \\     </select>
    \\    </label>
    \\   </div>
    \\  </div>
    \\
    \\  <div class="card">
    \\   <div class="lbl">Guidance, Sampling & Full-Duplex Input</div>
    \\   <div class="slgrid">
    \\    <div class="sl"><div class="slhead"><span>CFG Style</span><b id="vStyle">1.4</b></div>
    \\     <input id="rStyle" type="range" min="0" max="5" step="0.1" value="1.4"></div>
    \\    <div class="sl"><div class="slhead"><span>CFG Audio</span><b id="vAudio">0.6</b></div>
    \\     <input id="rAudio" type="range" min="0" max="5" step="0.1" value="0.6"></div>
    \\    <div class="sl"><div class="slhead"><span>CFG Role</span><b id="vRole">3.6</b></div>
    \\     <input id="rRole" type="range" min="0" max="6" step="0.1" value="3.6"></div>
    \\    <div class="sl"><div class="slhead"><span>Temperature</span><b id="vTemp">1.0</b></div>
    \\     <input id="rTemp" type="range" min="0.1" max="1.6" step="0.05" value="1.0"></div>
    \\    <div class="sl"><div class="slhead"><span>Top-K</span><b id="vTopK">30</b></div>
    \\     <input id="rTopK" type="range" min="1" max="128" step="1" value="30"></div>
    \\    <div class="sl"><div class="slhead"><span>Input Gain dB</span><b id="vGain">0</b></div>
    \\     <input id="rGain" type="range" min="-24" max="24" step="1" value="0"></div>
    \\   </div>
    \\   <div class="row" style="margin-top:12px;padding-top:10px;border-top:1px solid var(--bdr)">
    \\    <button id="btnMic" class="sm">Mic / Line-In: Off</button>
    \\    <label class="btn sm">Load Loop WAV<input id="fileIn" type="file"
    \\     accept=".wav,.mp3,.flac,.ogg,.m4a" style="display:none"></label>
    \\    <button id="btnClearLoop" class="sm">Clear Loop</button>
    \\    <span id="loopInfo" style="font-size:11px;color:var(--acc2)"></span>
    \\   </div>
    \\  </div>
    \\ </div>
    \\</div>
    \\<script>
    \\const SR=48000,SPF=1920;
    \\let ws=null,actx=null,nextTime=0,playing=false,rec=false,recChunks=[];
    \\let micNode=null,micStream=null,micBuf=[],loopPcm=null,loopPos=0,loopTimer=null;
    \\let prompts=[{text:'warm jazz piano',weight:1.0},{text:'disco funk',weight:0.0}];
    \\const PRESETS=['warm jazz piano','disco funk','lo-fi hip hop beats','ambient synth pad',
    \\ 'acoustic folk guitar','acid techno 303','soulful bass groove','orchestral strings'];
    \\const $=id=>document.getElementById(id);
    \\const cvs=$('scope'),g2=cvs.getContext('2d');
    \\let wave=new Float32Array(980);
    \\function drawWave(){
    \\ g2.fillStyle='#090b10';g2.fillRect(0,0,cvs.width,cvs.height);
    \\ g2.strokeStyle='#1e293b';g2.beginPath();g2.moveTo(0,46);g2.lineTo(cvs.width,46);g2.stroke();
    \\ g2.strokeStyle='#22d3ee';g2.lineWidth=1.8;g2.beginPath();
    \\ for(let i=0;i<wave.length;i++){const y=46-wave[i]*40;i?g2.lineTo(i,y):g2.moveTo(i,y);}
    \\ g2.stroke();
    \\}
    \\drawWave();
    \\function renderPrompts(){
    \\ const el=$('prompts');el.innerHTML='';
    \\ prompts.forEach((p,i)=>{
    \\  const d=document.createElement('div');d.className='pitem';
    \\  d.innerHTML=`<input type="text" value="${p.text.replace(/"/g,'&quot;')}">`+
    \\   `<input type="range" min="0" max="1" step="0.05" value="${p.weight}">`+
    \\   `<span style="font-size:12px;text-align:right">${p.weight.toFixed(2)}</span>`+
    \\   `<button class="sm">x</button>`;
    \\  const [ti,ri,sp,bt]=d.children;
    \\  ti.oninput=()=>{prompts[i].text=ti.value;};
    \\  ti.onchange=()=>{prompts[i].text=ti.value;sendCfg();};
    \\  ri.oninput=()=>{prompts[i].weight=+ri.value;sp.textContent=prompts[i].weight.toFixed(2);};
    \\  ri.onchange=()=>sendCfg();
    \\  bt.onclick=()=>{if(prompts.length>1){prompts.splice(i,1);renderPrompts();sendCfg();}};
    \\  el.appendChild(d);
    \\ });
    \\}
    \\PRESETS.forEach(name=>{
    \\ const b=document.createElement('span');b.className='pill';b.textContent=name;
    \\ b.onclick=()=>{prompts[0].text=name;prompts[0].weight=1.0;renderPrompts();sendCfg();};
    \\ $('presets').appendChild(b);
    \\});
    \\renderPrompts();
    \\$('btnAdd').onclick=()=>{prompts.push({text:'',weight:0.5});renderPrompts();};
    \\[['rStyle','vStyle'],['rAudio','vAudio'],['rRole','vRole'],['rTemp','vTemp'],
    \\ ['rTopK','vTopK'],['rGain','vGain']].forEach(([r,v])=>{
    \\ $(r).oninput=()=>$(v).textContent=$(r).value;
    \\ $(r).onchange=()=>sendCfg();
    \\});
    \\$('selRole').onchange=()=>sendCfg();
    \\$('chkMapper').onchange=()=>sendCfg();
    \\function cfgMsg(playOverride){
    \\ return JSON.stringify({type:'config',playing:playOverride??playing,
    \\  prompts:prompts.filter(p=>p.text.trim()&&p.weight>0),role:$('selRole').value,
    \\  cfg_style:+$('rStyle').value,cfg_audio:+$('rAudio').value,cfg_role:+$('rRole').value,
    \\  temperature:+$('rTemp').value,top_k:+$('rTopK').value,input_gain_db:+$('rGain').value,
    \\  use_mapper:$('chkMapper').checked});
    \\}
    \\function sendCfg(){if(ws&&ws.readyState===1)ws.send(cfgMsg());}
    \\function ensureAudio(){
    \\ if(!actx)actx=new (window.AudioContext||window.webkitAudioContext)({sampleRate:SR});
    \\ if(actx.state==='suspended')actx.resume();
    \\}
    \\function playFrame(ab){
    \\ ensureAudio();
    \\ const i16=new Int16Array(ab);
    \\ if(rec)recChunks.push(new Int16Array(i16));
    \\ const buf=actx.createBuffer(2,SPF,SR);
    \\ const ch0=buf.getChannelData(0),ch1=buf.getChannelData(1);
    \\ for(let i=0;i<SPF;i++){ch0[i]=i16[2*i]/32768;ch1[i]=i16[2*i+1]/32768;}
    \\ const step=Math.floor(SPF/wave.length);
    \\ for(let i=0;i<wave.length;i++)wave[i]=(ch0[i*step]+ch1[i*step])*0.5;
    \\ drawWave();
    \\ const now=actx.currentTime;
    \\ if(nextTime<now+0.02)nextTime=now+0.12;
    \\ const src=actx.createBufferSource();src.buffer=buf;src.connect(actx.destination);
    \\ src.start(nextTime);nextTime+=SPF/SR;
    \\ $('stBuf').textContent=Math.max(0,Math.round((nextTime-now)*1000))+' ms';
    \\}
    \\function setDot(){
    \\ const d=$('dot');d.className='dot'+(playing?' live':(ws&&ws.readyState===1?' ready':''));
    \\}
    \\function connectWs(){
    \\ const proto=location.protocol==='https:'?'wss:':'ws:';
    \\ ws=new WebSocket(`${proto}//${location.host}/v1/stream`);
    \\ ws.binaryType='arraybuffer';
    \\ ws.onopen=()=>{setDot();ws.send(cfgMsg(true));};
    \\ ws.onclose=()=>{
    \\  playing=false;setDot();$('btnPlay').textContent='Start Live Jam';
    \\ };
    \\ ws.onmessage=ev=>{
    \\  if(typeof ev.data==='string'){
    \\   const m=JSON.parse(ev.data);
    \\   if(m.type==='stats'){
    \\    $('stMs').textContent=m.ms.toFixed(1)+' ms';
    \\    $('stRt').textContent=m.rt.toFixed(2)+'x RT';
    \\    $('stFrm').textContent=m.frame;
    \\    if(m.tokens)$('stToks').textContent='style tokens: ['+m.tokens.join(', ')+']';
    \\   }
    \\  }else playFrame(ev.data);
    \\ };
    \\}
    \\ $('btnPlay').onclick=()=>{
    \\  ensureAudio();
    \\  if(!playing){
    \\   playing=true;nextTime=0;$('btnPlay').textContent='Stop Live Jam';setDot();
    \\   if(!ws||ws.readyState>1)connectWs();else ws.send(cfgMsg(true));
    \\  }else{
    \\   playing=false;$('btnPlay').textContent='Start Live Jam';setDot();
    \\   if(ws&&ws.readyState===1)ws.send(cfgMsg(false));
    \\  }
    \\ };
    \\$('btnReset').onclick=()=>{nextTime=0;if(ws&&ws.readyState===1)ws.send('{"type":"reset"}');};
    \\$('btnRec').onclick=()=>{
    \\ if(!rec){rec=true;recChunks=[];$('btnRec').classList.add('rec');$('btnRec').textContent='Stop & Save';}
    \\ else{
    \\  rec=false;$('btnRec').classList.remove('rec');$('btnRec').textContent='Record WAV';
    \\  let n=0;recChunks.forEach(c=>n+=c.length);if(!n)return;
    \\  const buf=new ArrayBuffer(44+n*2),v=new DataView(buf);
    \\  const ws4=(o,s)=>{for(let i=0;i<4;i++)v.setUint8(o+i,s.charCodeAt(i));};
    \\  ws4(0,'RIFF');v.setUint32(4,36+n*2,true);ws4(8,'WAVE');ws4(12,'fmt ');v.setUint32(16,16,true);
    \\  v.setUint16(20,1,true);v.setUint16(22,2,true);v.setUint32(24,SR,true);v.setUint32(28,SR*4,true);
    \\  v.setUint16(32,4,true);v.setUint16(34,16,true);ws4(36,'data');v.setUint32(40,n*2,true);
    \\  const out=new Int16Array(buf,44);let off=0;
    \\  recChunks.forEach(c=>{out.set(c,off);off+=c.length;});
    \\  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([buf],{type:'audio/wav'}));
    \\  a.download='tensorfold-mrt3-jam.wav';a.click();
    \\ }
    \\};
    \\$('btnMic').onclick=async()=>{
    \\ if(micStream){
    \\  micStream.getTracks().forEach(t=>t.stop());micStream=null;
    \\  if(micNode){micNode.disconnect();micNode=null;}
    \\  $('btnMic').classList.remove('on');$('btnMic').textContent='Mic / Line-In: Off';return;
    \\ }
    \\ ensureAudio();
    \\ micStream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:false,
    \\  noiseSuppression:false,autoGainControl:false}});
    \\ const src=actx.createMediaStreamSource(micStream);
    \\ micNode=actx.createScriptProcessor(1024,2,2);
    \\ micNode.onaudioprocess=e=>{
    \\  const l=e.inputBuffer.getChannelData(0);
    \\  const r=e.inputBuffer.numberOfChannels>1?e.inputBuffer.getChannelData(1):l;
    \\  for(let i=0;i<l.length;i++)micBuf.push(l[i],r[i]);
    \\  while(micBuf.length>=SPF*2){
    \\   const pkt=new Int16Array(SPF*2);
    \\   for(let i=0;i<SPF*2;i++)pkt[i]=Math.max(-32768,Math.min(32767,Math.round(micBuf[i]*32767)));
    \\   micBuf.splice(0,SPF*2);
    \\   if(ws&&ws.readyState===1&&playing)ws.send(pkt.buffer);
    \\  }
    \\ };
    \\ src.connect(micNode);micNode.connect(actx.destination);
    \\ $('btnMic').classList.add('on');$('btnMic').textContent='Mic / Line-In: LIVE';
    \\};
    \\$('fileIn').onchange=async e=>{
    \\ const f=e.target.files[0];if(!f)return;
    \\ ensureAudio();
    \\ const ab=await f.arrayBuffer();
    \\ const dec=await actx.decodeAudioData(ab);
    \\ const len=dec.length,l=dec.getChannelData(0),r=dec.numberOfChannels>1?dec.getChannelData(1):l;
    \\ loopPcm=new Int16Array(len*2);loopPos=0;
    \\ for(let i=0;i<len;i++){
    \\  loopPcm[2*i]=Math.max(-32768,Math.min(32767,Math.round(l[i]*32767)));
    \\  loopPcm[2*i+1]=Math.max(-32768,Math.min(32767,Math.round(r[i]*32767)));
    \\ }
    \\ if(loopTimer)clearInterval(loopTimer);
    \\ loopTimer=setInterval(()=>{
    \\  if(!loopPcm||!ws||ws.readyState!==1||!playing)return;
    \\  const pkt=new Int16Array(SPF*2);
    \\  for(let i=0;i<SPF;i++){
    \\   const idx=(loopPos+i)%len;pkt[2*i]=loopPcm[2*idx];pkt[2*i+1]=loopPcm[2*idx+1];
    \\  }
    \\  loopPos=(loopPos+SPF)%len;ws.send(pkt.buffer);
    \\ },40);
    \\ $('loopInfo').textContent=`${f.name} (${(len/SR).toFixed(1)}s)`;
    \\};
    \\$('btnClearLoop').onclick=()=>{
    \\ loopPcm=null;if(loopTimer){clearInterval(loopTimer);loopTimer=null;}
    \\ $('fileIn').value='';$('loopInfo').textContent='';
    \\};
    \\fetch('/v1/info').then(r=>r.json()).then(j=>{
    \\ $('sub').textContent=`${j.model} · Metal ${j.depthformer_mb.toFixed(0)} MB · mapper=${j.mapper?'on':'off'} · 48 kHz stereo`;
    \\}).catch(()=>{});
    \\</script>
    \\</body>
    \\</html>
;
