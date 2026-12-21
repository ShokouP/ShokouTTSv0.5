'use strict';
// A deterministic pronunciation plan is the only input. No arbitrary functions, files or network.
const fs=require('node:fs');
const engine=require('../index.js');
const plans=JSON.parse(fs.readFileSync(0,'utf8'));
if(!Array.isArray(plans) || plans.length>256)throw new Error('Expected up to 256 plans');
const stream=[];
for(const {plan,tone} of plans){
  const clip=engine.render(plan,{tone,allowMarked:true,pitch:143,rate:0.86,seed:241085});
  const meta=Buffer.from(JSON.stringify({spans:clip.spans,f0:Array.from(clip.pitchMs)}));
  const data=engine.toWav(clip).subarray(44);
  const prefix=Buffer.alloc(8);
  prefix.writeUInt32LE(meta.length);prefix.writeUInt32LE(data.length,4);
  stream.push(prefix,meta,data);
}
process.stdout.write(Buffer.concat(stream));
