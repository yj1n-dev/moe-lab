// Precision profiles represent memory layouts. Kernel support is engine dependent.
const inferModes={
 native:'原始权重 · A16',bf:'BF16 · 反量化',fp16:'FP16 · 反量化',
 w8a8:'W8A8 · INT8',fp8:'W8A8 · FP8',w4a8:'W4A8 · INT4 / INT8',
 w8a16:'W8A16 · INT8',int4:'W4A16 · INT4',mixed:'混合 · FP4 专家 / 其余 A16'
};
const trainModes={
 native:'原始精度驻留 · BF16 计算',bf:'BF16 · 反量化训练',fp16:'FP16 · 反量化训练',
 fp32:'FP32 分片 · BF16 计算',fp8:'FP8 混合 · BF16 主体',full:'FP32 权重与计算'
};
function inferPrecision(s){
 const a8=['w8a8','fp8','w4a8'].includes(s.weight);
 return {a:a8?1:2,w:['int4','w4a8'].includes(s.weight)?.5:['w8a8','w8a16','fp8'].includes(s.weight)?1:2};
}
function storage(m){
 let d=0,x=0,vision=0;
 for(let i=0;i<m.L;i++)for(const [key,[bytes,count]] of Object.entries(inventory[m.id].layers[i])){
  if(key==='vision')vision+=count;
  else if(key==='expert')x+=bytes;
  else if(key!=='host')d+=bytes;
 }
 return {dense:d/m.D,expert:x/m.X,vision};
}
function trainingPrecision(m,s){
 const native=s.precision==='native',full=s.precision==='full',wide=full||s.precision==='fp32';
 const stats=storage(m);
 const act=full?4:s.precision==='fp8'?1:2;
 const master=wide||s.master==='none'?0:s.master==='fp32'?4:2;
 const moments=s.moment==='fp32'?8:s.moment==='bf'?4:2+8/256;
 return {dense:native?stats.dense:wide?4:2,expert:native?stats.expert:wide?4:2,
  vision:s.trainVision?stats.vision:0,act,grad:Number(s.grad),compute:full?4:2,
  opt:master+moments,master,moments,native};
}
