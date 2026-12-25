// Shared settings for the initial view and reset. Preserve the requested card
// count and group size when selecting a model with fewer routed experts.
function initialProfiles(m){
 const p=structuredClone(defaults);
 Object.assign(p.mega,{P:896,ep:16,cp:2,prompt:1024,out:1024});
 Object.assign(p.fsdp,{P:896,fs:896,ep:m.id?128:896,efsdp:m.id?7:1,cp:2,
  seq:2048,entropyChunk:0,precision:'bf',trainVision:!m.id,grad:2,eagerAttn:!m.id,fused:!!m.id,entropy:!m.id,cpu:true,master:'none'});
 Object.assign(p.infer,{tp:16,dp:m.id?8:28,ep:m.id?128:448,seq:2048,input:1024,bs:448,
  vision:!m.id,weight:'bf',graphs:12});
 Object.assign(p.rl,{backend:'fsdp',prompts:224,samples:4,prompt:1024,out:1024,
  bucket:.25,paramOff:true,optimOff:true,buffer:'host',ref:'cpu'});
 if(m.id===1||m.id===3){
  p.rl.backend='mega';p.rl.ref='offload';
  Object.assign(p.mega,{P:1024,ep:128});
 }
 return p;
}
function compatibleProfiles(state,from,to){
 const next=structuredClone(state),before=initialProfiles(from),after=initialProfiles(to);
 for(const [scope,fields] of [['fsdp',['ep','efsdp']],['infer',['ep','dp']]]){
  if(fields.every(k=>next[scope][k]===before[scope][k])&&next.fsdp.P===before.fsdp.P&&next.infer.tp===before.infer.tp)
   for(const k of fields)next[scope][k]=after[scope][k];
 }
 if(from.id!==to.id){
  next.rl.profile=next.rl.actorExtra=next.infer.graphGiB=0;
  if(from.L!==to.L){next.mega.trainLayout='';next.infer.layout=''}
  for(const key of ['trainVision','fused','entropy','eagerAttn'])if(next.fsdp[key]===before.fsdp[key])next.fsdp[key]=after.fsdp[key];
  next.infer.vision=after.infer.vision;
 }
 return next;
}
