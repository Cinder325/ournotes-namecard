/* R00: local responsive UI. Network failures never retry a mutation. */
const $=id=>document.getElementById(id);
let token=window.STUDIO_TOKEN,job=null,state=null,connected=false,instance=null;
let activeFrame=0,picks=new Set(),selectionTouched=false,signature='',playing=null;
let sourceURL=null,roi=null,roiImage=null,down=null,pollTimer=null,fetching=false;
const pending=new Map();window.studioFeedback=[];window.studioRequests=[];
const labels={uploaded:'文件已导入，可以生成预览。',planning:'正在离线生成，请稍候……',preview_ready:'预览完成，请检查画面并选择实装帧。',approved:'预览已确认；点击实装才会操作模拟器。',executing:'正在实装，请勿操作模拟器。',completed:'实装完成，保存与返回主页已验证。',failed:'任务已停止，请查看原因。',stopped:'任务已停止，现场和已有预览均保留。',interrupted:'任务已中断；现场已保留，没有自动重新实装。'};
const media=p=>'/media/'+job+'/'+p.replaceAll('\\','/').split('/').map(encodeURIComponent).join('/');
const selected=()=>[...picks].sort((a,b)=>a-b);
const portraitStyles={portrait_words:'文字发束',portrait_color:'色面发束',portrait_bust:'上半身拼贴'};
const isPortrait=style=>Object.hasOwn(portraitStyles,style);
const isCard=style=>style==='portrait_card';
const enhanced=style=>isCard(style)||isPortrait(style);
function portraitChoices(available){
  const group=$('portraitChoices');
  $('modelHint').classList.toggle('hidden',available);
  if(!available){
    if(enhanced($('style').value))$('style').value='silhouette';
    group?.remove();$('cardChoice')?.remove();return;
  }
  if(group)return;
  const card=new Option('增强人像 · 可实装','portrait_card');card.id='cardChoice';$('style').prepend(card);
  if(!job)$('style').value='portrait_card';
  const options=document.createElement('optgroup');options.id='portraitChoices';options.label='离线人像';
  for(const [value,label] of Object.entries(portraitStyles))options.append(new Option(label,value));
  $('style').append(options);
}
function target(){
  return {profile:$('device').value,sets:[+$('firstSet').value,+$('lastSet').value]};
}
for(const id of ['firstSet','lastSet']){
  for(let i=1;i<=10;i++)$(id).add(new Option('Set '+i,i));
  $(id).onchange=invalidate;
}
$('goInstall').onclick=e=>{e.preventDefault();$('install').scrollIntoView({behavior:'smooth'})};
$('locked').onchange=invalidate;
// The decoder owns frame numbers. Player time only requests a position.
let clip=null,hand=new Set(),pageStart=0,stripRows=[],stripVersion=0,clipProblem='',stillRequest=0;
const pageSize=12,manual=()=>$('sampling').value==='manual';
const idsSorted=()=>[...hand].sort((a,b)=>a-b);
const pretty=n=>Number(n.toFixed(4)).toString();
const atFrame=t=>Math.min(clip.frames-1,Math.max(0,Math.round(t*clip.fps)));
function videoOptions(){
  const span={start_seconds:+$('start').value,duration:$('duration').value===''?null:+$('duration').value};
  if(manual())return {...span,sampling:'manual',frame_ids:idsSorted(),max_frames:hand.size};
  return {...span,sampling:$('sampling').value,fps:$('sampling').value==='fixed'?+$('fps').value:1,
    max_frames:$('maxframes').value===''?null:+$('maxframes').value};
}
function clipBounds(start,duration){
  const first=atFrame(start||0);
  const end=duration==null?clip.frames:Math.min(clip.frames,first+Math.max(1,Math.round(duration*clip.fps)));
  return [first,end];
}
function timeError(){
  if(clipProblem)return clipProblem;
  if(!clip)return '正在分析原帧和动作变化…';
  if(!$('start').validity.valid||+$('start').value>=clip.duration||!$('duration').validity.valid)return '请检查起点与时长，起点不能超过片尾。';
  if(manual()){
    if(!hand.size)return '请先勾选至少一张原帧。';
    const [first,end]=clipBounds(+$('start').value,$('duration').value===''?null:+$('duration').value);
    for(const id of hand)if(id<first||id>=end)return '原帧 #'+id+' 超出片段 #'+first+'～#'+(end-1)+'，请取消该帧或调整起点和时长。';
    return '';
  }
  if(!$('maxframes').validity.valid)return '数量可留空，或填写大于 0 的整数。';
  if($('sampling').value==='fixed'&&(!$('fps').validity.valid||+$('fps').value>clip.fps+1e-7))return '采样率不能高于原片 '+pretty(clip.fps)+' fps。';
  return '';
}
function estimate(){
  if(!clip||timeError())return '';
  if(manual())return '手选 '+hand.size+' 张 · 按原片顺序';
  const o=videoOptions(),[first,end]=clipBounds(o.start_seconds,o.duration);
  const amount=end-first;
  const max=o.max_frames||Infinity;
  if(o.sampling==='smart'){
    const rows=clip.recommendation.ids;
    if(first===0&&amount===clip.frames&&rows)return '智能取帧 '+Math.min(max,rows.length)+' 张 · 保留停留动作的中间帧';
    return '逐段分析画面变化后确定数量，可先预选查看。';
  }
  const n=o.sampling==='all'?amount:Math.min(amount,Math.ceil(amount*o.fps/clip.fps));
  return '预计取 '+Math.min(max,n)+' 张，实际帧号以解码为准。';
}
function chooseFrames(ids){
  hand=new Set(ids);$('sampling').value='manual';$('timelineTools').open=true;syncHand();invalidate();
}
function syncHand(){
  for(const el of $('filmstrip').children)el.setAttribute('aria-pressed',String(hand.has(+el.dataset.index)));
  $('timelineSummary').textContent='浏览原帧与手动选帧'+(manual()?' · 已选 '+hand.size+' 张':'');
  $('timeline').replaceChildren();
  if(!manual()||!clip)return;
  const sorted=idsSorted(),shown=sorted.length>36?sorted.filter(i=>i>=pageStart&&i<pageStart+pageSize):sorted;
  for(const i of shown){
    const el=document.createElement('button');el.textContent='#'+i+' · '+(i/clip.fps).toFixed(3)+'s ×';
    el.title='移除原帧 #'+i;el.onclick=()=>{hand.delete(i);chooseFrames(hand)};$('timeline').append(el);
  }
  if(sorted.length>36)$('timeline').append('仅列出本页的已选帧。');
}
function displayStrip(){
  $('filmstrip').replaceChildren();
  for(const row of stripRows){
    const tile=document.createElement('button'),im=new Image();im.src='data:image/jpeg;base64,'+row.image;im.alt='';
    tile.dataset.index=row.index;tile.title='选择或取消原帧 #'+row.index;tile.append(im,'#'+row.index+' · '+row.time.toFixed(3)+'s');
    tile.onclick=()=>{
      if(hand.has(row.index))hand.delete(row.index);else hand.add(row.index);
      chooseFrames(hand);$('jumpFrame').value=row.index;$('atTime').value=pretty(row.time);
      showSourceStill(row.index);
    };
    $('filmstrip').append(tile);
  }
  $('pageInfo').textContent='#'+pageStart+' – #'+stripRows.at(-1)?.index+' / '+clip.frames+' 帧';
  syncHand();gates();
}
async function showSourceStill(i){
  const prev=++stillRequest,id=job;
  try{
    const [item]=await api('/api/source-frames',{id,start:i,count:1,large:true},45000);
    if(id!==job||prev!==stillRequest)return;
    $('sourceVideo').pause();$('sourceVideo').classList.add('hidden');$('sourceImg').classList.remove('hidden');
    $('sourceImg').src='data:image/jpeg;base64,'+item.image;
    roiImage=$('sourceImg');$('sourceImg').onload=roiMode;
    $('sourceCaption').textContent='待选原帧 #'+i+' · '+item.time.toFixed(3)+' 秒';
    if(state?.frames?.length)$('previewCaption').textContent='上次生成的拼贴 · 选择下方成品返回对照';
  }catch(e){if(id===job&&prev===stillRequest)$('error').textContent=e.message}
}
async function loadStrip(first){
  if(!clip)return;
  const v=++stripVersion,id=job;
  pageStart=Math.min(clip.frames-1,Math.max(0,first));$('jumpFrame').value=pageStart;
  $('atTime').value=pretty(pageStart/clip.fps);$('pageInfo').textContent='读取原帧…';
  stripRows=[];$('filmstrip').replaceChildren();gates();
  try{
    const rows=await api('/api/source-frames',{id,start:pageStart,count:Math.min(pageSize,clip.frames-pageStart)},45000);
    if(job!==id||v!==stripVersion)return;
    stripRows=rows;displayStrip();
  }catch(e){if(v===stripVersion)$('pageInfo').textContent=e.message}
}
function resetClip(s){
  ++stripVersion;++stillRequest;clip=null;clipProblem='';hand=new Set();stripRows=[];pageStart=0;
  $('timelineTools').open=false;$('timelineTools').classList.toggle('hidden',s.media_type!=='video');
  $('timeline').replaceChildren();$('filmstrip').replaceChildren();$('pageInfo').textContent='';$('suggestion').textContent='';
  const o=s.options||{};
  $('sampling').value=o.frame_ids||o.times?'manual':o.sampling||(o.fps&&!isPortrait(o.style)?'fixed':'smart');
  $('start').value=o.start_seconds??0;$('duration').value=o.duration??'';
  $('maxframes').value=o.sampling==='manual'?'':o.max_frames??'';$('fps').value=o.fps??1;
  $('recommendation').textContent='正在分析视频帧率和动作变化…';
  if(s.media_type==='video')inspectClip(s);
}
async function inspectClip(s){
  const id=s.id;
  try{
    const info=await api('/api/video-info',{id},120000);
    if(job!==id)return;
    clip=info;const rec=info.recommendation;
    $('recommendation').textContent=pretty(info.fps)+' fps · '+info.frames+' 帧 · '+pretty(info.duration)+' 秒。'+
      (rec.partial?'分段估算':'推荐')+'固定 '+pretty(rec.rate)+' fps（每 '+rec.stride+' 帧取 1 张）'+(rec.ids?'，智能取帧共 '+rec.ids.length+' 张。':'。');
    $('jumpFrame').max=info.frames-1;$('atTime').max=info.duration;
    if(manual()){
      hand=new Set(s.options?.frame_ids||s.options?.times?.map(atFrame)||[]);
      if(hand.size)pageStart=hand.values().next().value;
    }
    syncHand();if($('timelineTools').open)loadStrip(pageStart);
  }catch(e){if(job===id){clipProblem=e.message;$('recommendation').textContent='分析未完成，可重新导入或刷新重试。'}}
  finally{gates()}
}
$('timelineTools').ontoggle=()=>{if($('timelineTools').open&&!stripRows.length&&clip)loadStrip(pageStart)};
$('sampling').onchange=()=>{
  if(manual())$('timelineTools').open=true;else hand.clear();
  syncHand();invalidate();
};
$('prevPage').onclick=()=>loadStrip(pageStart-pageSize);
$('nextPage').onclick=()=>loadStrip(pageStart+pageSize);
$('jump').onclick=()=>{
  const i=$('jumpFrame').valueAsNumber;
  if(!Number.isInteger(i)||i<0||i>=clip.frames){$('suggestion').textContent='帧号应为 0～'+(clip.frames-1);return}
  $('suggestion').textContent='';loadStrip(i);showSourceStill(i);
};
$('jumpFrame').onkeydown=e=>{if(e.key==='Enter')$('jump').click()};
$('selectPage').onclick=()=>chooseFrames([...hand,...stripRows.map(r=>r.index)]);
$('removePage').onclick=()=>{stripRows.forEach(r=>hand.delete(r.index));chooseFrames(hand)};
$('fromPicks').onclick=()=>chooseFrames(selected().map(i=>state.frames[i].source_index??atFrame(state.frames[i].time)));
$('clearTimes').onclick=()=>chooseFrames([]);
$('autoTimes').onclick=()=>{$('sampling').value='smart';$('sampling').onchange()};
function addTime(t){
  if(!Number.isFinite(t)||t<0||t>=clip.duration){$('suggestion').textContent='请填入片尾之前的秒数。';return}
  const idx=atFrame(t);
  $('suggestion').textContent=hand.has(idx)?'已选中该原帧，不重复添加。':'已对齐到 #'+idx;
  chooseFrames([...hand,idx]);loadStrip(idx);showSourceStill(idx);
}
$('addTime').onclick=()=>addTime($('atTime').valueAsNumber);
$('pickNow').onclick=()=>addTime($('sourceVideo').currentTime);
$('watchSource').onclick=()=>{
  ++stillRequest;$('sourceVideo').classList.remove('hidden');$('sourceImg').classList.add('hidden');
  $('sourceCaption').textContent='原始视频 · 暂停后可取当前帧';
  roiImage=$('sourceVideo');roiMode();
  $('sourceVideo').play().catch(()=>{$('suggestion').textContent='此编码无法直接播放，可以用原帧浏览。'});
};
$('useRate').onclick=()=>{$('sampling').value='fixed';$('fps').value=clip.recommendation.rate;$('sampling').onchange()};
$('editSamples').onclick=()=>action('editSamples',async()=>{
  const opts=videoOptions(),id=job;
  const instant=opts.sampling==='smart'&&!opts.max_frames&&!opts.start_seconds&&!opts.duration&&clip.recommendation.ids;
  const ids=instant||await api('/api/sample',{id,options:opts},600000);
  if(id!==job)return;
  chooseFrames(ids);if(ids.length)loadStrip(ids[0]);
  $('timelineTools').scrollIntoView({block:'nearest'});
});
function currentOptions(){
  const style=$('style').value,video=state?.media_type==='video';
  if(isPortrait(style))return video?{style,start_seconds:+$('start').value,duration:$('duration').value===''?5:+$('duration').value}:{style};
  const o=isCard(style)?{style}:{subject:$('subject').value,style,roi:$('subject').value==='box'?roi:null,
    max_layers:+$('budget').value,minimum_layer_ratio:0,quality:$('quality').value,seed:7};
  return video?{...o,...videoOptions()}:o;
}
function sameOptions(){
  if(!state?.options||state.device?.file!==$('device').value)return false;
  const saved=state.options,now=currentOptions();
  if(!isPortrait(now.style)&&state.media_type==='video'&&Boolean(now.frame_ids)!==Boolean(saved.times||saved.frame_ids))return false;
  if(saved.times&&clip&&now.frame_ids){if(JSON.stringify(saved.times.map(atFrame))!==JSON.stringify(now.frame_ids))return false;delete now.frame_ids}
  if(!saved.sampling){delete now.sampling;if(saved.duration===undefined&&now.duration===null)delete now.duration}
  return Object.keys(now).every(k=>JSON.stringify(now[k])===JSON.stringify(saved[k]));
}
function schedule(delay=900){clearTimeout(pollTimer);pollTimer=setTimeout(refresh,delay)}
function lost(){connected=false;$('connectionBanner').classList.remove('hidden');$('connectionText').textContent='后台连接中断';$('error').textContent='连接已中断，正在重新核对状态。操作不会自动重复提交。若后台未启动，请双击“拼贴工作台.cmd”。';gates();schedule(1000)}
function syncReportButton(){
  const show=!!$('error').textContent.trim()||['failed','stopped','interrupted'].includes(state?.status);
  $('errorTools').classList.toggle('hidden',!show);
}
function redactReport(text){
  let value=String(text??'').replace(/(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?/g,'<设备地址>').replace(/[a-z]:[\\/](?:[^\\/\n:*?"<>|]+[\\/])+/ig,'<本机路径>/');
  for(const key of ['account','address','file']){
    const term=state?.device?.[key];if(term?.length>2)value=value.replaceAll(term,'<本地配置>');
  }
  return value.replace(/(X-Studio-Token\s*[:=]\s*)[^\s,;]+/gi,'$1<已隐藏>').replace(/\b(token|password|passwd|secret|api[_-]?key|cookie)\b(\s*[:=]\s*)[^\s,;]+/gi,'$1$2<已隐藏>');
}
async function copyText(text){
  if(navigator.clipboard?.writeText){await navigator.clipboard.writeText(text);return}
  const area=document.createElement('textarea');area.value=text;area.style.position='fixed';area.style.opacity='0';document.body.append(area);area.select();
  const ok=document.execCommand('copy');area.remove();if(!ok)throw Error('浏览器不允许复制');
}
async function fetchLocal(path,init={},timeout=12000){
  const abort=new AbortController(),timer=setTimeout(()=>abort.abort(),timeout),at=performance.now();
  try{const response=await fetch(path,{...init,signal:abort.signal});const epoch=response.headers.get('X-Studio-Instance');if(instance&&epoch&&epoch!==instance){instance=epoch;connected=false;$('reviewed').checked=false;schedule(0)}if(!response.ok){let detail;try{detail=(await response.json()).error}catch{}const e=Error(detail||'后台返回错误 '+response.status);e.http=true;throw e}return response}
  catch(e){if(!e.http){lost();throw Error('与本机后台的连接中断；未重复提交，请等待重连。')}throw e}
  finally{clearTimeout(timer);if(init.method){window.studioRequests.push({path,ms:performance.now()-at});if(window.studioRequests.length>100)window.studioRequests.shift()}}
}
async function api(path,data,timeout=12000){return (await fetchLocal(path,{method:'POST',headers:{'Content-Type':'application/json','X-Studio-Token':token},body:JSON.stringify(data)},timeout)).json()}
function feedback(e){
  const el=e.target.closest('button,input,select,summary,.drop');if(!el)return;
  const at=performance.now();el.classList.add('pressed');setTimeout(()=>el.classList.remove('pressed'),170);
  requestAnimationFrame(()=>{window.studioFeedback.push({control:el.id||el.type||el.tagName,type:e.type,ms:performance.now()-at,trusted:e.isTrusted});if(window.studioFeedback.length>200)window.studioFeedback.shift()});
}
document.addEventListener('pointerdown',feedback,true);document.addEventListener('input',feedback,true);document.addEventListener('change',feedback,true);
function busy(id,on){const b=$(id);if(!b)return;b.classList.toggle('busy',on);b.setAttribute('aria-busy',String(on))}
async function action(id,fn){
  if(pending.has(id))return;pending.set(id,true);busy(id,true);gates();$('error').textContent='';
  await new Promise(resolve=>requestAnimationFrame(resolve));
  try{await fn();$(id)?.classList.add('done-flash');setTimeout(()=>$(id)?.classList.remove('done-flash'),300)}
  catch(e){$('error').textContent=e.message||String(e)}
  finally{pending.delete(id);busy(id,false);gates();schedule(150)}
}
function invalidate(){if(playing){clearInterval(playing);playing=null;$('play').textContent='播放拼贴预览'}$('reviewed').checked=false;gates()}
function portraitMode(on){
  const video=state?.media_type==='video',card=isCard($('style').value);
  if(document.body.classList.contains('portrait')===on&&document.body.classList.contains('cardMode')===card)return;
  document.body.classList.toggle('cardMode',card);
  document.body.classList.toggle('portrait',on);
  $('deviceLabel').textContent=on?'本地库存配置':'素材与实操设备';
  for(const id of ['subject','budget','quality'])$(id).disabled=on||card;
  $('reviewed').checked=false;
  if(!state)return;
  if(!on&&state.frames?.length)showFrame(activeFrame);
  if(on||!state.frames?.length){
    $('sourceCaption').textContent='原始画面';
    $('sourceImg').classList.toggle('hidden',video);$('sourceVideo').classList.toggle('hidden',!video);
    roiImage=video?$('sourceVideo'):$('sourceImg');
  }
  roiMode();
}
function portraitResult(ready){
  const panel=$('portraitResult'),key=ready?job+'/'+state.work:'';
  if((panel.dataset.key||'')===key)return;
  panel.dataset.key=key;panel.classList.toggle('hidden',!ready);$('originalPair').classList.toggle('hidden',ready);
  panel.querySelectorAll('video').forEach(v=>v.pause());
  $('portraitReview').open=false;$('portraitPreview').replaceChildren();$('portraitComparison').replaceChildren();
  const link=$('portraitDownload');link.removeAttribute('href');
  if(!ready)return;
  $('sourceVideo').pause();
  const info=state.offline,video=state.media_type==='video';
  const url=name=>media(state.work+'/'+name);
  function display(id,name,alt){
    const element=document.createElement(video?'video':'img');
    if(video){element.controls=true;element.preload='metadata';element.playsInline=true}
    else element.alt=alt;
    element.src=url(name);$(id).append(element);
  }
  display('portraitPreview',info.preview,'离线人像成品');
  display('portraitComparison',info.comparison,'原片与拼贴对照');
  link.href=url(info.preview);link.download=portraitStyles[info.style]+(video?'.mp4':'.png');
  const layers=info.min_layers===info.max_layers?info.max_layers:info.min_layers+'～'+info.max_layers;
  $('portraitStats').textContent=[portraitStyles[info.style],video?Number(info.duration.toFixed(2))+' 秒':'',info.count+' 个布局',layers+' 层',info.reused?'已沿用原表情':''].filter(Boolean).join(' · ');
  const shots=info.fallback_shots;
  const letters=(info.word_hair_shots||[]).filter(s=>!shots.includes(s));
  const reason=info.style==='portrait_bust'?' 衣领不可见或空间不足，保留头部构图。':' 保留原始文字发束。';
  const messages=[];
  if(shots.length)messages.push('镜头 '+shots.join('、')+reason);
  if(letters.length)messages.push((video?'镜头 '+letters.join('、')+' ':'')+'发色、库存或图层空间不匹配，沿用文字发束。');
  $('portraitFallback').classList.toggle('hidden',!messages.length);
  $('portraitFallback').textContent=messages.join(' ');
}
function gates(){
  syncReportButton();
  const portrait=isPortrait($('style').value),savedPortrait=isPortrait(state?.options?.style);
  const card=isCard($('style').value);
  portraitMode(portrait);
  $('budgetPolicy').textContent=`最多 ${$('budget').value} 层，含全部遮挡层；有细节收益就继续添加，收益不足时允许少用，不凑层数。`;
  const styleNotes={silhouette:'黑白剪影：使用真实黑背景和笔记纸构成形状与孔洞；纸纹会保留。视频建议选择完整画面。',
    portrait_card:'建议使用单人近景，小脸会尝试自动取景到上半身。按已校准素材重排，未校准的发色可能变成黑底或白纸。请检查头发和双眼。',
    portrait_bust:'建议选择肩颈清楚的单人图。图片按发色搭配整张素材，尝试还原衣领、手势和手中物品。视频沿用同一角色的发束和表情变化，补肩颈和衣领。仅供离线预览。',
    portrait_words:'让同一角色的文字沿发束排列，保留眉眼与口型。',portrait_color:'用整张背景叠出刘海、肩前发束和衣领。适合深色或粉色长发。发色不匹配、素材或空间不足时，关联镜头一起保留原始文字发束。'};
  $('styleHelp').textContent=styleNotes[$('style').value]||styleNotes.silhouette;
  const running=state&&['planning','executing'].includes(state.status),hasFrames=!portrait&&!savedPortrait&&!!state?.frames?.length;
  const matches=sameOptions(),enoughLayers=hasFrames&&(state.frames||[]).every(f=>Number.isInteger(f.layers)&&f.layers>=1&&f.layers<=(card?200:+$('budget').value)),ready=connected&&hasFrames&&matches&&enoughLayers&&['preview_ready','approved','completed'].includes(state.status);
  const anyMutation=['generate','approve','execute','resume','drop','movie','editSamples'].some(id=>pending.has(id));
  const video=state?.media_type==='video',frozen=!!running||anyMutation;
  const handMode=video&&!portrait&&manual(),clipError=video&&!portrait?timeError():'';
  const invalidClip=video&&(portrait?(!$('start').validity.valid||!$('duration').validity.valid||($('duration').value!==''&&
      (+$('duration').value<.2||+$('duration').value>20))):!!clipError);
  $('timelineError').textContent=clipError;
  $('sampleCount').textContent=video&&!portrait?estimate():'';
  $('rateBox').classList.toggle('hidden',$('sampling').value!=='fixed');
  $('limitBox').classList.toggle('hidden',handMode);
  $('timelineTools').querySelectorAll('input,button').forEach(el=>el.disabled=frozen||!clip);
  $('prevPage').disabled=frozen||!clip||!pageStart;
  $('nextPage').disabled=frozen||!clip||pageStart+pageSize>=clip.frames;
  $('selectPage').disabled=$('removePage').disabled=frozen||!stripRows.length;
  $('fromPicks').disabled=frozen||!clip||!hasFrames||!picks.size;
  $('sampling').disabled=frozen;
  $('useRate').disabled=frozen||!clip;
  $('editSamples').disabled=frozen||!clip||!!clipError;
  $('editSamples').textContent=pending.has('editSamples')?'正在取帧…':handMode?'查看已选原帧':'预选并编辑';
  for(const id of ['start','duration'])$(id).disabled=frozen||!video;
  for(const id of ['fps','maxframes'])$(id).disabled=frozen||!video||handMode;
  for(const id of ['firstSet','lastSet','locked','convertCard','useCard'])$(id).disabled=frozen;
  for(const id of ['subject','budget','quality'])$(id).disabled=frozen||portrait||card;
  $('device').disabled=frozen||(!portrait&&$('locked').checked);
  $('deviceLock').textContent='锁定模拟器配置 · '+($('device').selectedOptions[0]?.textContent||'请先配置设备');
  const dest=target(),validTarget=$('locked').checked&&dest.sets[0]<=dest.sets[1]&&!!dest.profile;
  const bound=JSON.stringify(dest.sets)===JSON.stringify(state?.approval?.sets)&&dest.profile===state?.approval?.profile;
  const capacity=Math.max(0,9*(dest.sets[1]-dest.sets[0]+1));
  const tooMany=picks.size>90?'一次实装最多 90 张。保留所有预览，减少勾选后再实装。':
    picks.size>capacity?'所选 Set 最多容纳 '+capacity+' 张。请扩大页码范围或减少勾选。':'';
  $('selectionTools').classList.toggle('hidden',!hasFrames||state.frames.length<2);
  $('pickAll').disabled=$('pickNone').disabled=frozen;
  $('pickFit').disabled=frozen||!capacity||!picks.size||picks.size<=capacity;
  $('pickFit').textContent='等距保留 '+capacity+' 张';
  $('pickInfo').textContent=tooMany||'可导出全部勾选画面';
  $('style').disabled=frozen;
  if(portrait)$('locked').checked=false;
  $('generate').disabled=!connected||!job||!!running||anyMutation||pending.has('stop')||!$('device').value||invalidClip;
  $('generate').textContent=pending.has('generate')?'正在提交生成…':state?.execution_attempted?'生成新试稿（保留旧现场）':'生成离线预览';
  $('reviewed').disabled=!ready||anyMutation||!!state?.execution_attempted;
  const approved=validTarget&&bound&&hasFrames&&state?.status==='approved'&&JSON.stringify(selected())===JSON.stringify(state.approval?.indices||[]);
  $('approve').disabled=!!tooMany||!validTarget||!ready||!$('reviewed').checked||!picks.size||anyMutation||!!state.execution_attempted||approved;
  $('approve').textContent=pending.has('approve')?'正在确认…':approved?'已确认所选预览':'确认所选预览';
  $('execute').disabled=!!tooMany||!ready||!approved||!$('reviewed').checked||anyMutation||!!state.execution_attempted;
  $('execute').textContent=pending.has('execute')?'正在提交实装…':'实装到模拟器';
  $('stop').classList.toggle('hidden',!running);$('pause').classList.toggle('hidden',state?.status!=='executing');
  $('pause').disabled=$('stop').disabled=!connected||pending.has('stop')||!!state?.stop_requested;
  $('pause').textContent=$('stop').textContent=pending.has('stop')||state?.stop_requested?'正在停止，等待当前操作结束…':state?.status==='executing'?'暂停实装':'停止当前任务';
  $('export').disabled=!connected||!state?.manifest||!hasFrames||!matches||!picks.size||frozen||pending.has('export');
  $('play').disabled=!hasFrames||state.frames.length<2||!picks.size||frozen;
  document.querySelectorAll('.frame input').forEach(el=>{el.disabled=frozen;el.checked=picks.has(+el.dataset.index)});
  const cp=state?.checkpoint,canResume=!!cp&&!portrait&&!running;
  $('resumeBox').classList.toggle('hidden',!canResume);
  $('approvalActions').classList.toggle('hidden',canResume);
  $('reviewLabel').classList.toggle('hidden',canResume);
  if(canResume){
    const phases={preparing:'准备布局',prepared:'准备检索空位',scanning:'核对空位',insufficient:'重查空位',home:'名片主页',new_intent:'核对是否新建',placing:'摆放',placed:'核对保存前画面',save_intent:'核对上次保存'};
    $('resumeTitle').textContent='已保存 '+cp.saved+' / '+cp.total+' 张 · '+(cp.page?'Set '+cp.page+' 第 '+cp.slot+' 格 · ':'')+(phases[cp.phase]||cp.phase)+' · 已核对 '+cp.layers+' 层';
    $('resumeHelp').textContent=['placing','placed','new_intent'].includes(cp.phase)?
      '请保留上次的同一张草稿和当前图层，不要重新建卡。将先核对草稿及未完成的操作。':
      cp.phase==='save_intent'?'先核对是否已保存。请停在原 Set 名片主页，无法证明保存成功时会停止。':'请停在原账号的编号 Set 主页，将核对未用空位。';
  }
  $('sameScene').disabled=frozen;
  $('resume').disabled=!connected||!canResume||!bound||!validTarget||!$('sameScene').checked||frozen||
    JSON.stringify(selected())!==JSON.stringify(state?.approval?.indices||[]);
  $('pickStat').textContent=picks.size||'—';
  let reason=!connected?'后台连接中断，正在重连。':running?'当前任务进行中，预览确认暂不可用。':state?.execution_attempted?'旧实装现场保留。可生成新的离线试稿，实装不会自动重来。':!hasFrames?'先生成预览。':!matches?'设置已变化，请重新生成；当前显示的仍是上次预览。':!picks.size?'请至少选择一帧。':!$('reviewed').checked?'勾选“已检查”后，即可确认预览。':approved?'已确认，只有点击实装才会操作模拟器。':'可以确认所选预览。';
  if(hasFrames&&state.options?.style==='text'&&!running)reason='这是历史文字稿。请按当前拼贴方式重新生成，再确认实装。';
  if(hasFrames&&matches&&!enoughLayers&&!running)reason='预览图层数无效或超出当前上限，请重新生成。';
  if(portrait)reason='请先切换到可实装模式，再生成预览。';
  else if(ready&&!state.execution_attempted&&!validTarget)reason=dest.sets[0]>dest.sets[1]?'结束 Set 不能小于起始 Set。':'请核对账号、地址和页码，勾选锁定模拟器配置。';
  if(hasFrames&&matches&&!running&&!state.execution_attempted&&tooMany)reason=tooMany;
  if(canResume)reason=(!bound||JSON.stringify(selected())!==JSON.stringify(state.approval.indices))?'请恢复原设备、Set 和勾选画面。可刷新页面重新载入断点。':
    !validTarget?'请重新锁定原模拟器配置。':'按原会话继续，已保存的名片将跳过。';
  $('gateReason').textContent=reason;
  if(!portrait&&state?.device?.address)$('executeInfo').textContent='目标 '+state.device.account+' · '+state.device.address+' ｜ Set '+dest.sets.join(' – ')+' ｜ 所选 '+picks.size+' 张。只新建，不覆盖。';
  const stale=(portrait||savedPortrait)&&state?.options&&!matches&&!running;
  const offlineReady=portrait&&matches&&state?.status==='offline_ready'&&!!state.offline;
  portraitResult(connected&&offlineReady);
  $('movieTools').classList.toggle('hidden',!(video&&(offlineReady||hasFrames&&!!state.manifest)));
  $('movie').disabled=frozen||!connected||!video||!matches||!(offlineReady||hasFrames&&!!state.manifest&&picks.size);
  $('movie').textContent=pending.has('movie')?'正在合成原声视频…':'导出原声视频 · MP4';
  $('movieHint').textContent=portrait?'只导出拼贴成品和原声。原片无音轨时导出静音视频。':
   '按原始时间点衔接勾选成品，保留片段时长。首尾用最近的成品补足，取消勾选不会剪断原声。无音轨时导出静音视频。';
  if(stale&&$('error').textContent===state.error)$('error').textContent='';
  $('log').parentElement.classList.toggle('hidden',!!stale||portrait&&!state?.logs?.length);
  $('progress').style.width=Math.round((stale?0:state?.progress||0)*100)+'%';
  $('status').textContent=!connected?'本机后台未连接。':pending.has('generate')?'正在提交离线生成请求…':pending.has('execute')?'正在核对实装请求…':
    running&&state.progress_message?state.progress_message:clipError?clipError:invalidClip?'请检查起始秒数和离线人像时长（0.2～20 秒）。':
    !$('device').value?'请选择已有本地库存的配置。':stale?'设置已变化，请重新生成预览。':offlineReady?'离线人像完成。下载仅包含成品，不含原片、对照或布局。':
    hasFrames&&!matches&&!running&&!state?.execution_attempted?reason:labels[state?.status]||'等待导入文件。';
}
const gallerySize=36;
let galleryStart=0;
function drawGallery(start){
  const frames=state.frames||[];
  galleryStart=Math.max(0,Math.min(start,Math.max(0,frames.length-1)));
  $('frames').replaceChildren();
  frames.slice(galleryStart,galleryStart+gallerySize).forEach((f,n)=>{
    const i=galleryStart+n,item=document.createElement('div');item.className='frame';item.dataset.index=i;
    item.classList.toggle('active',i===activeFrame);const im=new Image();im.loading='lazy';im.src=media(f.preview);item.append(im);
    const text=document.createElement('span');text.textContent=(i+1)+' · '+f.time.toFixed(2)+'s · '+f.layers+' 层';item.append(text);
    const check=document.createElement('input');check.type='checkbox';check.dataset.index=i;check.setAttribute('aria-label','选择画面 '+(i+1));check.checked=picks.has(i);
    check.disabled=['planning','executing'].includes(state.status)||pending.has('movie');
    check.onclick=e=>e.stopPropagation();check.onchange=e=>{e.stopPropagation();selectionTouched=true;check.checked?picks.add(i):picks.delete(i);invalidate()};item.append(check);
    item.onclick=()=>showFrame(i);$('frames').append(item);
  });
  $('galleryNav').classList.toggle('hidden',frames.length<=gallerySize);
  $('prevGallery').disabled=!galleryStart;$('nextGallery').disabled=galleryStart+gallerySize>=frames.length;
  $('galleryInfo').textContent=(galleryStart+1)+' – '+Math.min(galleryStart+gallerySize,frames.length)+' / '+frames.length;
}
$('prevGallery').onclick=()=>drawGallery(galleryStart-gallerySize);
$('nextGallery').onclick=()=>drawGallery(galleryStart+gallerySize);
function markRows(ids){picks=new Set(ids);selectionTouched=true;invalidate()}
$('pickAll').onclick=()=>markRows(state.frames.map(f=>f.index));
$('pickNone').onclick=()=>markRows([]);
$('pickFit').onclick=()=>{
  const [a,b]=target().sets,n=9*(b-a+1),ids=selected();
  markRows(Array.from({length:n},(_,i)=>ids[Math.round(i*(ids.length-1)/(n-1))]));
};
function showFrame(i){
  ++stillRequest;
  if(isPortrait($('style').value)||!state?.frames?.length)return;$('sourceVideo').pause();activeFrame=(i+state.frames.length)%state.frames.length;const f=state.frames[activeFrame];
  $('preview').src=media(f.preview);$('preview').classList.remove('hidden');$('previewEmpty').classList.add('hidden');$('layerStat').textContent=f.layers;
  $('previewCaption').textContent=`画面 ${activeFrame+1} · ${f.time.toFixed(2)} 秒 · ${f.layers} 层`;
  $('previewWarning').textContent=f.warning||'';$('previewWarning').classList.toggle('hidden',!f.warning);
  if(activeFrame<galleryStart||activeFrame>=galleryStart+gallerySize)drawGallery(Math.floor(activeFrame/gallerySize)*gallerySize);
  if(state.media_type==='video'){$('sourceVideo').classList.add('hidden');$('sourceImg').classList.remove('hidden');$('sourceImg').src=media(f.source_frame||f.target);roiImage=$('sourceImg');$('sourceImg').onload=roiMode;$('sourceCaption').textContent='当前原帧 '+(f.source_index===undefined?'':'#'+f.source_index)+' · '+f.time.toFixed(3)+' 秒'}
  document.querySelectorAll('.frame').forEach(el=>el.classList.toggle('active',+el.dataset.index===activeFrame));
}
function paint(s){
  if(state?.id===s.id&&s.updated_at&&state.updated_at>s.updated_at)return;
  if(state?.status==='executing'&&s.status==='preview_ready')$('reviewed').checked=false;
  if(state&&state.revision!==s.revision){
    picks.clear();selectionTouched=false;activeFrame=0;$('reviewed').checked=false;
    if(playing){clearInterval(playing);playing=null;$('play').textContent='播放拼贴预览'}
  }
  const unchanged=state?.id===s.id&&state?.updated_at===s.updated_at;
  if(s.checkpoint?.updated!==state?.checkpoint?.updated||state?.id!==s.id)$('sameScene').checked=false;
  if(state?.status==='executing'&&s.status!=='executing')$('locked').checked=false;
  state=s;if(!unchanged||s.error)$('error').textContent=s.error||'';
  const log=(s.logs||[]).join('\n');if($('log').textContent!==log){$('log').textContent=log;$('log').scrollTop=$('log').scrollHeight}
  $('frameStat').textContent=s.frames?.length||'—';
  const sig=[s.id,s.revision,s.frames?.length||0,s.frames?.at(-1)?.layout_sha256].join('/');
  if(sig!==signature){
    signature=sig;
    if(!selectionTouched)picks=new Set((s.frames||[]).map((f,i)=>i));
    drawGallery(galleryStart);
    if(s.frames?.length)showFrame(Math.min(activeFrame,s.frames.length-1));else{
      $('preview').classList.add('hidden');$('preview').removeAttribute('src');$('previewEmpty').classList.remove('hidden');$('layerStat').textContent='—';
      $('previewWarning').classList.add('hidden');$('previewCaption').textContent='拼贴成品预览';
      if(s.media_type==='video'&&roiImage===$('sourceImg'))original(s,sourceURL||media(s.source));
    }
  }
  $('executeInfo').textContent=s.device&&!isPortrait(s.options?.style)?`目标：${s.device.account} · ${s.device.address}。将按所选顺序新建、保存并返回；不会覆盖旧作品。`:'请先生成并检查预览。';gates();
}
function profiles(rows){const signature=JSON.stringify(rows);if($('device').dataset.signature===signature)return;const previous=$('device').value;$('device').replaceChildren();for(const p of rows){const o=document.createElement('option');o.value=p.file;o.textContent=`${p.account} · ${p.address}${p.recommended?'（推荐）':''}`;$('device').append(o)}if(rows.some(p=>p.file===previous))$('device').value=previous;$('device').dataset.signature=signature}
async function bootstrap(){
  const b=await (await fetchLocal('/api/bootstrap',{},4000)).json();if(b.version!==window.STUDIO_VERSION||b.card_limit!==90||!Number.isInteger(b.default_set)){connected=false;throw Error('后台仍是旧版本，请等待当前任务结束后重新打开拼贴工作台。不会把新风格提交给旧算法。')}const changed=instance&&instance!==b.instance;instance=b.instance;token=b.token||token;connected=true;
  $('connectionBanner').classList.add('hidden');$('connectionText').textContent='本机运行 · 素材不上传到云端';profiles(b.profiles);portraitChoices(b.portrait_available);
  if(!$('firstSet').dataset.initialized){
    $('firstSet').value=$('lastSet').value=b.default_set||1;$('firstSet').dataset.initialized='1';
  }
  $('checkpoints').classList.toggle('hidden',!b.recoveries?.length);
  $('recoveryList').replaceChildren();
  for(const row of b.recoveries||[]){
    const a=document.createElement('a');a.href='#'+row.id;
    a.textContent=(row.status==='executing'?'运行中 · ':'继续 · ')+(row.sets?'Set '+row.sets.join('–')+' · ':'')+new Date(row.updated*1000).toLocaleString();
    a.onclick=e=>{if(row.id===job){e.preventDefault();$('install').scrollIntoView({behavior:'smooth'})}};
    $('recoveryList').append(a);
  }
  if(changed){$('reviewed').checked=false;$('locked').checked=false;$('sameScene').checked=false}
  return b;
}
async function refresh(){
  if(fetching)return;fetching=true;
  try{if(!connected)await bootstrap();if(job){const current=job;const d=await (await fetchLocal('/api/job/'+current,{},5000)).json();if(job===current)paint(d)}else gates()}
  catch(e){if(connected)$('error').textContent=e.message;syncReportButton()}
  finally{fetching=false;schedule(connected?(state&&['planning','executing'].includes(state.status)?400:1200):1400)}
}
function original(s,url){
  $('sourceVideo').pause();$('sourceCaption').textContent='原始画面';
  $('sourceEmpty').classList.add('hidden');$('filename').textContent=s.source_name;$('videoOptions').classList.toggle('hidden',s.media_type!=='video');
  $('sourceImg').classList.toggle('hidden',s.media_type!=='image');$('sourceVideo').classList.toggle('hidden',s.media_type!=='video');
  if(s.media_type==='image'){$('sourceImg').src=url;roiImage=$('sourceImg');$('sourceImg').onload=roiMode}
  else{$('sourceVideo').src=url;roiImage=$('sourceVideo');$('sourceVideo').onloadeddata=roiMode;$('sourceVideo').onerror=()=>{$('sourceCaption').textContent='浏览器不能直接播放这个编码；仍可尝试离线抽帧。'}}
}
async function restore(id){
  job=id;const s=await (await fetchLocal('/api/job/'+job)).json();
  if(enhanced(s.options?.style)){
    if($('portraitChoices'))$('style').value=s.options.style;
  }else if(s.options?.style==='silhouette'){
    $('subject').value=s.options.subject;$('style').value='silhouette';$('quality').value=s.options.quality;
    $('budget').value=s.options.max_layers;$('budgetLabel').textContent=s.options.max_layers;roi=s.options.roi;
  }
  resetClip(s);
  if(s.device)$('device').value=s.device.file;
  if(s.approval?.sets){$('firstSet').value=s.approval.sets[0];$('lastSet').value=s.approval.sets[1]}
  if(s.approval&&!isPortrait(s.options?.style)){picks=new Set(s.approval.indices);selectionTouched=true}
  original(s,media(s.source));paint(s);
}
async function upload(file){
  if(!file)return;
  await action('drop',async()=>{
    if(state&&['planning','executing'].includes(state.status))throw Error('请先等待或停止当前任务。');
    const r=await fetchLocal('/api/upload',{method:'POST',headers:{'X-Studio-Token':token,'X-File-Name':encodeURIComponent(file.name)},body:file},120000);const s=await r.json();
    galleryStart=0;$('movieStatus').textContent='';$('locked').checked=false;$('reviewed').checked=false;
    job=s.id;history.replaceState(null,'','#'+job);state=null;picks=new Set();selectionTouched=false;signature='';roi=null;roiImage=null;activeFrame=0;invalidate();$('roiCanvas').style.display='none';
    if(sourceURL)URL.revokeObjectURL(sourceURL);sourceURL=URL.createObjectURL(file);resetClip(s);original(s,sourceURL);paint(s);
  });
}
function roiMode(){
  const box=!enhanced($('style').value)&&$('subject').value==='box';$('boxHelp').classList.toggle('hidden',!box);const c=$('roiCanvas');
  if(!box||!roiImage){c.style.display='none';return}const w=roiImage.naturalWidth||roiImage.videoWidth,h=roiImage.naturalHeight||roiImage.videoHeight;if(!w||!h)return;
  const factor=Math.min(1,1600/Math.max(w,h));c.width=Math.round(w*factor);c.height=Math.round(h*factor);c.style.display='block';$('sourceImg').classList.add('hidden');$('sourceVideo').classList.add('hidden');drawROI();
}
function drawROI(){const c=$('roiCanvas'),ctx=c.getContext('2d');ctx.drawImage(roiImage,0,0,c.width,c.height);if(roi){const [a,b,d,e]=roi;ctx.fillStyle='#3475df28';ctx.fillRect(a*c.width,b*c.height,(d-a)*c.width,(e-b)*c.height);ctx.strokeStyle='#246ce0';ctx.lineWidth=Math.max(2,c.width/250);ctx.strokeRect(a*c.width,b*c.height,(d-a)*c.width,(e-b)*c.height)}}
function point(e){const r=$('roiCanvas').getBoundingClientRect();return [Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))]}
$('roiCanvas').onpointerdown=e=>{down=point(e);$('roiCanvas').setPointerCapture(e.pointerId)};
$('roiCanvas').onpointermove=e=>{if(!down)return;const p=point(e);roi=[Math.min(down[0],p[0]),Math.min(down[1],p[1]),Math.max(down[0],p[0]),Math.max(down[1],p[1])];drawROI()};
$('roiCanvas').onpointerup=()=>{down=null;invalidate()};
$('subject').onchange=()=>{invalidate();if($('subject').value!=='box'&&state){$('roiCanvas').style.display='none';$('sourceImg').classList.toggle('hidden',state.media_type!=='image');$('sourceVideo').classList.toggle('hidden',state.media_type!=='video')}roiMode()};
$('budget').oninput=()=>{$('budgetLabel').textContent=$('budget').value;invalidate()};
['quality','device','fps','maxframes','style'].forEach(id=>$(id).onchange=invalidate);
['start','duration','maxframes','fps'].forEach(id=>$(id).oninput=invalidate);
$('convertCard').onclick=$('useCard').onclick=()=>{$('style').value='portrait_card';invalidate();$('generate').focus()};
$('generate').onclick=()=>action('generate',async()=>{
  const opt=currentOptions();invalidate();galleryStart=0;$('movieStatus').textContent='';
  if(state?.execution_attempted){const s=await api('/api/fork',{id:job});job=s.id;history.replaceState(null,'','#'+job);state=s}
  picks=new Set();selectionTouched=false;signature='';paint(await api('/api/generate',{id:job,options:opt,profile:$('device').value}));
});
$('approve').onclick=()=>action('approve',async()=>paint(await api('/api/approve',{target:target(),id:job,sha:state.manifest_sha256,indices:selected()})));
$('execute').onclick=()=>action('execute',async()=>paint(await api('/api/execute',{target:target(),id:job,sha:state.manifest_sha256,indices:selected()})));
$('pause').onclick=$('stop').onclick=()=>action('stop',async()=>paint(await api('/api/stop',{id:job})));
$('reviewed').onchange=gates;
$('sameScene').onchange=gates;
$('resume').onclick=()=>action('resume',async()=>{
  const {updated}=state.checkpoint;
  $('sameScene').checked=false;
  paint(await api('/api/resume',{target:target(),id:job,sha:state.manifest_sha256,indices:selected(),updated},60000));
});
$('play').onclick=()=>{
  if(playing){invalidate();return}
  const items=selected();let k=0;
  const bounds=clip?clipBounds(state.options.start_seconds,state.options.duration):null;
  const next=()=>{
    const idx=items[k],to=items[(k+1)%items.length];
    showFrame(idx);k=(k+1)%items.length;
    const tick=f=>f.hold_start!=null&&clip?f.hold_start/clip.fps:f.time;
    const from=idx===items[0]&&bounds?bounds[0]/clip.fps:tick(state.frames[idx]);
    const until=to>idx?tick(state.frames[to]):bounds?bounds[1]/clip.fps:from+1;
    const dt=until-from;
    playing=setTimeout(next,Math.max(12,dt*1000));
  };
  $('play').textContent='暂停预览';next();
};
$('movie').onclick=()=>action('movie',async()=>{
  const offline=isPortrait(state.options.style);
  $('movieStatus').textContent='正在读取原片音轨…';
  try{
    const r=await fetchLocal('/api/export-video',{method:'POST',headers:{'Content-Type':'application/json','X-Studio-Token':token},
      body:JSON.stringify({id:job,revision:state.revision,indices:offline?null:selected(),sha:state.manifest_sha256})},3600000);
    const url=URL.createObjectURL(await r.blob()),a=document.createElement('a');
    const audio=r.headers.get('X-Namecard-Audio');
    a.href=url;a.download='OurNotes-拼贴'+(audio==='source'?'原声':'静音')+'.mp4';a.click();setTimeout(()=>URL.revokeObjectURL(url),60000);
    $('movieStatus').textContent=audio==='source'?'已导出拼贴和原片音轨。':audio==='silent'?'已保留原音轨，原片这一段本身为静音。':'原片没有音轨，已导出静音视频。';
  }catch(e){$('movieStatus').textContent=e.message;throw e}
});
$('export').onclick=()=>action('export',async()=>{const r=await fetchLocal('/api/export',{method:'POST',headers:{'Content-Type':'application/json','X-Studio-Token':token},body:JSON.stringify({id:job,indices:selected(),sha:state.manifest_sha256})});const url=URL.createObjectURL(await r.blob());const a=document.createElement('a');a.href=url;a.download='名片预览与布局.zip';a.click();setTimeout(()=>URL.revokeObjectURL(url),10000)});
$('drop').onclick=()=>{if(pending.has('drop'))return;$('file').value='';$('file').click()};$('file').onchange=e=>upload(e.target.files[0]);$('drop').ondragover=e=>e.preventDefault();$('drop').ondrop=e=>{e.preventDefault();upload(e.dataTransfer.files[0])};
$('reconnect').onclick=()=>{connected=false;refresh()};
$('copyReport').onclick=async()=>{
  const hint=$('reportHint');hint.textContent='正在生成报告…';
  try{
    if(!job||!connected||($('error').textContent&&$('error').textContent!==state?.error))throw Error('no backend');
    const report=await (await fetchLocal('/api/job/'+job+'/report',{},8000)).text();
    await copyText(report);hint.textContent='已复制修复报告。分享前请再次检查隐私信息。';
  }catch(e){
    try{
      const lines=['# OurNotes-Namecard 报错报告（仅来自前端）','','请根据以下信息定位问题并给出最小修复补丁；信息不足时请说明还需要什么。','',
        '- 程序版本: '+window.STUDIO_VERSION,'- 任务ID: '+(job||'（无）'),'- 状态: '+(state?.status||'（未知）'),
        '- 错误信息: '+redactReport($('error').textContent||e.message||'（无错误文本）'),'- 浏览器: '+navigator.userAgent,'',
        '## 最近任务日志（最多 40 条）',...((state?.logs||[]).slice(-40).map(redactReport)),'','（连接中断时仅能复制前端可见信息。）'];
      await copyText(lines.join('\n'));hint.textContent='已复制前端错误摘要，可直接粘贴给 AI。';
    }catch(_){hint.textContent='复制失败，请手动选中上方错误文字后复制。'}
  }
};
window.addEventListener('hashchange',()=>{const id=location.hash.slice(1);if(/^[a-f0-9]{32}$/.test(id)&&id!==job)location.reload()});
(async()=>{try{const b=await bootstrap();const id=/^[a-f0-9]{32}$/.test(location.hash.slice(1))?location.hash.slice(1):b.active;if(id)await restore(id);gates()}catch(e){$('error').textContent=e.message}finally{schedule()}})();
