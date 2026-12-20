/* A small source–filter speech synthesizer, written for comparative listening.
   All timing is in milliseconds. Frequency targets are illustrative, not surviving data.
   MIT. No network, audio samples, platform TTS, third-party DSP or model weights. */
(function(root){
'use strict';
const FS=24000, PI=Math.PI, tau=2*PI;
const vowel={
 i:[269,2280,3050],e:[407,2058,2700],ɛ:[565,1800,2530],a:[754,1425,2510],ɑ:[745,1075,2490],
 ɔ:[572,891,2480],o:[445,813,2480],u:[313,776,2200],ɯ:[345,1370,2340],ə:[482,1485,2470],
 ɨ:[337,1665,2490],ɤ:[464,1140,2460],ɐ:[665,1420,2530],ʉ:[320,1550,2190],y:[280,1770,2190],
 ø:[412,1610,2110],œ:[558,1500,2210],ɪ:[388,1990,2600],ʊ:[410,1035,2300],æ:[695,1720,2490],
 ɜ:[520,1540,2490],ʌ:[623,1180,2570],ɒ:[672,913,2410]
};
const sonorant={
 ɱ:[257,1120,2310],ʋ:[334,1120,2410],m:[248,1020,2300],n:[275,1610,2530],ŋ:[268,1710,2160],ɲ:[284,2220,2800],ɳ:[258,1460,2040],ɴ:[267,1060,2190],
 j:[272,2320,3080],w:[298,714,2180],ɥ:[265,1830,2090],ɰ:[332,1310,2190],
 l:[372,1400,2810],ɭ:[387,1330,2080],ʎ:[360,2090,2710],
 r:[425,1510,2260],ɾ:[430,1550,2310],ɹ:[411,1310,1610],ɻ:[432,1210,1550]
};
const fric={
 // noise centre, width, weaker peak, amplitude, vowel locus
 s:[6800,1580,4350,.34,1740],z:[6500,1600,4520,.25,1740],
 ʃ:[2920,990,4950,.39,1770],ʒ:[2800,1030,4900,.29,1740],
 ʂ:[2510,930,3810,.35,1350],ʐ:[2310,820,3700,.24,1310],
 ɕ:[4010,1190,5960,.39,2150],ʑ:[3870,1200,5900,.25,2130],
 ɬ:[3160,1810,5350,.26,1490],ɮ:[2890,1850,5050,.24,1510],
 f:[6100,4020,2750,.19,1080],v:[5260,3650,2770,.13,1100],
 ɸ:[4450,3020,1430,.15,940],β:[4130,3400,1540,.12,1030],
 θ:[5390,2580,7520,.17,1680],ð:[4480,2650,7240,.13,1690],
 x:[1880,1180,4080,.27,1660],ɣ:[1760,1060,3900,.15,1590],
 χ:[1460,1230,3260,.29,1140],ʁ:[1500,1070,3150,.18,1140],
 ç:[3340,1720,5890,.24,2170],ʝ:[3210,1660,5580,.19,2190],
 ʕ:[1310,975,2700,.12,1070],ħ:[1560,1170,2870,.2,1150],
 h:[1760,2020,2980,.075,1380],ɦ:[1560,2030,3090,.065,1380]
};
const plosive={
 p:[730,1780,1960,4740,.25],b:[750,1840,1820,4730,.15],
 t:[1760,2880,5930,3750,.44],d:[1730,2870,5600,3470,.24],
 c:[2280,2940,3460,5050,.36],ɟ:[2230,2950,3280,5010,.19],
 ʈ:[1390,1890,2790,4250,.37],ɖ:[1360,1870,2530,4100,.19],
 k:[1640,2200,2020,2820,.47],g:[1610,2190,1950,2810,.28],
 q:[1110,2300,1370,2430,.52],ɢ:[1120,2280,1340,2310,.29]
};
const voiced='bdgɖɟɢzʒʐʑɮvβðɣʁʝʕɦ', nasal='mnŋɲɳɴɱ', slides='wjɥɰ';
const cap=(x,lo,hi)=>Math.min(hi,Math.max(lo,x)),mix=(a,b,t)=>a+(b-a)*t;
const smooth=x=>{x=cap(x,0,1);return x*x*(3-2*x)};
const morph=(a,b,t)=>[mix(a[0],b[0],t),mix(a[1],b[1],t),mix(a[2],b[2],t)];
const has=(s,k)=>!!s&&s.mods.includes(k);
function makeScore(plan,opts={}){
 if(!plan||!plan.ok)throw new Error(plan?.why||'缺少解析结果');
 const rate=cap(+opts.rate||1,.55,1.45), seg=plan.parts, targets=[], timed=[];
 const vowelPos=plan.first, long=seg[vowelPos].mods.includes('ː');
 const grade=(tar,p,i)=>{
  const b=seg[i-1],u=seg[i+1];let f=tar.slice();
  if(has(p,'̠'))f[1]-=148;
  if(has(p,'ʲ'))f=morph(f,sonorant.j,.56);
  if(has(p,'ʷ'))f=morph(f,sonorant.w,.53);
  const prev=seg.slice(Math.max(0,i-3),i);
  if(has(p,'ˤ')||p.v&&prev.some(x=>has(x,'ˤ')))f=[f[0]+103,Math.max(f[0]+330,f[1]*.78),f[2]-145];
  else if(p.v&&b&&'qɢχʁ'.includes(b.c))f=[f[0]+56,f[1]*.9,f[2]-60];
  if(p.v&&u&&'qɢ'.includes(u.c))f=morph(f,[615,1120,2320],.11);
  return f
 };
 seg.forEach((p,i)=>{
  const c=p.c,b=seg[i-1],u=seg[i+1],nb=u&&u.v?u:b&&b.v?b:seg[vowelPos],ref=vowel[nb.c]||vowel.ə;
  let f;
  if(vowel[c])f=vowel[c];
  else if(sonorant[c])f=sonorant[c];
  else if(plosive[c]){
   const v=plosive[c];
   const k='kg'.includes(c),j=cap(.5*(ref[1]-1470),-340,515);
   f=[('qɢ'.includes(c)?480:280),v[0]+(k?j:0),v[1]+(k?j*.59:0)]
  }else if(c==='ʔ')f=ref;
  else if(fric[c])f='hɦ'.includes(c)?ref:[390,fric[c][4],('ʂʐ'.includes(c)?1850:2560)];
  else throw new Error('未建模 '+c);
  targets.push(grade(f,p,i))
 });
 const spans=[];let ms=0;
 function add(kind,dur,i,f,lvl,air=0,noise=null,extra={}){
  let t=dur/Math.pow(rate,kind==='burst'?.22:1);
  const item=Object.assign({kind,start:ms,dur:t,i,f,lvl,air,noise},extra);
  timed.push(item);ms+=t;return item;
 }
 const silence=[315,1480,2530];
 add('rest',18,-1,targets[0],0);
 seg.forEach((p,i)=>{
  const start=ms,c=p.c,next=seg[i+1],before=seg[i-1],f=targets[i],a=targets[i-1]||f,b=targets[i+1]||f;
  const devoice=has(p,'̥'),isVoiced=!devoice&&voiced.includes(c),
    asp=has(p,'ʰ'),breathy=has(p,'ʱ'),round=has(p,'ʷ'),glt=next&&next.c==='ʔ';
  const final=i>vowelPos&&!p.v&&!seg.slice(i).some(n=>n.v);
  if(p.v){
   const adjacent=!!((before&&before.v)||(next&&next.v));
   let len=p.weak?68:has(p,'ː')?287:adjacent?i===vowelPos?130:102:!next?232:glt?166:plosive[next.c]?150:183;
   if(next&&next.v&&has(next,'ː'))len=63;
   if(before&&before.v&&has(before,'ː'))len=68;
   const lag=before&&plosive[before.c]?33:before&&before.c==='ʔ'?12:50;
   let onset=!before||before.c==='ʔ'||before.c==='h'?f:morph(a,f,before.v?.45:before&&has(before,'ʰ')?.69:.37);
   if(before&&has(before,'ʷ'))onset=morph(sonorant.w,onset,.25);
   const away=!next||glt?f:morph(f,b,next.v?.47:next&&plosive[next.c]?.56:.58);
   add('vowel',len,i,f,p.weak?.6:1,breathy?.18:.015,null,{onset,away,lag,weak:p.weak,glot:glt,terminal:!next,nasal:has(p,'̃')});
  }else if(plosive[c]){
   let v=plosive[c],cl=final?51:p.aff?36:isVoiced?54:29;
   if(before&&!before.v)cl=before.c==='s'?38:25;
   add('closure',cl,i,f,isVoiced?.43:0,0,null,{nasal:true});
   let gain=v[4]*(final?.41:.80);
   add('burst',p.aff?6:final?9:12,i,f,0,0,[v[2],c==='p'||c==='b'?2450:1370,v[3],gain]);
   if(!p.aff){
    if(asp||breathy){
     add('aspiration',asp?79:47,i,morph(f,b,.74),breathy?.26:0,.55,[v[2],2300,v[3],.068],{onset:f,away:b,lag:37})
    }else if(!isVoiced&&!final){
     add('aspiration','kgq'.includes(c)?17:8,i,morph(f,b,.48),0,.26)
    }
   }
   if(round&&(!next||next.c!=='w'))add('glide',48,i,morph(f,sonorant.w,.77),.58,.03,null,{onset:f,away:morph(sonorant.w,b,.23),lag:24});
   if(has(p,'ʲ'))add('glide',39,i,sonorant.j,.63,.02);
  }else if(c==='ʔ'){
   add('glottal',before?52:36,i,f,0);
   if(next&&next.v)add('attack',15,i,b,.45,.015,null,{creak:true})
  }else if(sonorant[c]){
   const nose=nasal.includes(c),trill='rɾ'.includes(c),glide=slides.includes(c);
   let dur=trill?(c==='ɾ'?38:final?90:64):glide?final?99:before&&slides.includes(before.c)?45:73:nose?final?120:96:93;
   if(before&&next&&!before.v&&!next.v&&!trill)dur*=.72;
   if(final&&next&&next.c==='ʔ')dur+=17;
   const n=devoice?(c==='l'?fric.ɬ:[f[1],1510,f[2],.146]):null;
   let amp=devoice?0:nose?.6:glide?.68:.67;
   add(nose?'nasal':trill?'trill':glide?'glide':'liquid',dur,i,f,amp,devoice?.31:breathy?.23:.023,n,{nasal:nose,trill,glot:glt,terminal:!next,onset:!before?f:morph(a,f,.7),away:!next||glt?f:morph(f,b,.24),lag:26});
   if(asp)add('aspiration',51,i,morph(f,b,.55),0,.5);
  }else if(fric[c]){
   let h=c==='h'||c==='ɦ',v=fric[c];
   let dur=p.aff?79:h?99:final?138:next&&!next.v?102:130;
   add('frication',dur,i,f,isVoiced?.57:0,h?.47:.055,v,{onset:h?f:morph(a,f,.88),away:h?f:morph(f,b,.2),lag:21,terminal:!next});
   if(asp)add('aspiration',61,i,morph(f,b,.56),0,.48);
  }
  spans.push({phone:c+p.mods,start:+start.toFixed(2),end:+ms.toFixed(2)});
 });
 const end=ms;add('rest',51,-1,silence,0);
 return {segments:timed,ms,end,spans,first:vowelPos,long}
}
function render(plan,opts={}){
 const score=makeScore(plan,opts),{segments,ms,end}=score, count=Math.ceil(ms*FS/1000);
 if(!(count>0&&count<=FS*8))throw new Error('演示超出单音节长度');
 let seed=(opts.seed|0)||1572535;
 function random(){seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return ((seed>>>0)/2147483648-1)}
 let wave=new Float32Array(count),amp=new Float32Array(count),noisy=new Float32Array(count);
 const base=cap(+opts.pitch||119,80,208),size=cap(+opts.scale||1,.89,1.19);
 const mem1=new Float64Array(5),mem2=new Float64Array(5),cc=new Float64Array(5),rr=new Float64Array(5),gg=new Float64Array(5);
 let s1=0,s2=0,z1=0,z2=0,phase=.87,delta=.004,pulse=1,noisePrior=0,lp=0,prior=0;
 const rad=v=>-tau*v/FS;
 let segi=0,seg=segments[0];
 const window=24, startV=segments.find(u=>u.kind==="vowel").start;
 for(let pos=0;pos<count;pos+=window){
  let t=1000*pos/FS;
  while(segi+1<segments.length&&t>=seg.start+seg.dur){segi++;seg=segments[segi]}
  const prev=segments[segi-1]||seg,next=segments[segi+1]||seg,local=t-seg.start,left=Math.max(0,seg.dur-local);
  let f=seg.f,vl=seg.lvl,air=seg.air,env=1,fr=1;
  if(seg.onset)f=morph(seg.onset,f,smooth(local/Math.min(seg.dur*.53,seg.lag)));
  if(seg.away)f=morph(seg.away,f,smooth(left/Math.min(seg.dur*.5,seg.lag+7)));
  const p=cap((t-12)/Math.max(1,end-12),0,1);
  if(seg.kind==='vowel'){
   const tt=local/seg.dur;
   f=[f[0]*(1+.031*Math.sin(tt*PI)-.023*tt),f[1]*(1-.017*tt),f[2]*(1+.015*Math.sin(tt*PI))];
   env*=.945+.06*Math.sin((tt+.1)*PI);
  }
  if(seg.trill)env*=1-.87*Math.pow(Math.sin(PI*(local+1.6)/32),8);
  if(seg.glot)env*=.24+.76*smooth(left/23);
  if(seg.terminal)env*=smooth(left/Math.min(seg.dur*.66,seg.trill?28:seg.kind==='vowel'?96:67));
  if(seg.kind==='aspiration'){env*=.67+.33*Math.sin(PI*local/seg.dur)}
  if(seg.kind==='burst')fr=Math.exp(-2.5*local/seg.dur);
  else if(seg.noise)fr=smooth((local+2)/(prev.kind==='burst'?5:18))*smooth((left+1)/21);
  if(!prev.lvl&&vl)vl*=smooth((local+1)/(seg.kind==='attack'?6:14));
  if(!next.lvl&&vl&&!seg.glot&&!seg.terminal)vl*=smooth(left/(next.kind==='closure'?14:18));
  if(seg.lvl&&prev.lvl&&local<8)vl=mix(prev.lvl,vl,smooth(local/8));
  if(!prev.air&&air)air*=smooth((local+1)/8);
  if(!next.air&&air)air*=smooth(left/9);
  const constrict=seg.creak?1:seg.glot?1-smooth(left/55):0;
  const phon=cap((t-startV)/Math.max(112,(end-startV-45)),0,1);
  const drift=1.015+.114*Math.sin(PI*(p+.043))-.225*p*p+.012*Math.sin(26.4*p);
  const contour=plan.tone==='˧˥'?.991+.35*smooth(phon):plan.tone==='˥˩'?1.314-.535*smooth(phon):plan.tone==='˧'?1.03+.026*Math.sin(4*p):drift;
  const pitch=base*(contour-.23*constrict);
  const fv=[f[0],f[1],f[2],3490+f[2]*.083,4610+f[1]*.064];
  const bw=seg.nasal?[83,270,284,335,455]:[58+f[0]*.032,94,148,229,310];
  for(let j=0;j<5;j++){
   const radius=Math.exp(-PI*bw[j]/FS),angle=tau*fv[j]*size/FS;
   cc[j]=2*radius*Math.cos(angle);rr[j]=radius*radius;gg[j]=1-cc[j]+rr[j];
  }
  const noise=seg.noise||[2200,1500,4600,0];
  const r1=Math.exp(-PI*noise[1]/FS),r2=Math.exp(-PI*1730/FS),
    b1=2*r1*Math.cos(-rad(noise[0])),b2=2*r2*Math.cos(-rad(noise[2]));
  let u=seg.kind==='closure'?.33:1;
  for(let j=pos;j<Math.min(count,pos+window);j++){
   let n=(random()+random()+random()),noiseDiff=n-.75*noisePrior;noisePrior=n;
   phase+=delta;
   if(phase>=1){phase-=1;delta=pitch/FS*(1+(.013+.22*constrict)*random());pulse=1+(.043+.33*constrict)*random()}
   const op=.448-.099*constrict+.039*Math.sin(6.4*p),closing=.171-.044*constrict+.018*Math.sin(8*p+.4);
   // Derivative of a smooth glottal-flow pulse followed by the closed phase.
   let g=phase<op?Math.sin(PI*phase/op):phase<op+closing?-op/closing*Math.sin(PI*(phase-op)/closing):0;
   const a=(.013+.039*p*p+.042*(phase>.25&&phase<.68?1:0))*n;
   let drive=(g*pulse+a)*vl+n*air*.85;
   lp+=.78*(drive-lp);
   let filtered=lp;
   for(let j2=0;j2<5;j2++){
    let cur=gg[j2]*filtered+cc[j2]*mem1[j2]-rr[j2]*mem2[j2];
    mem2[j2]=mem1[j2];mem1[j2]=cur;filtered=cur
   }
   const val=filtered-.54*prior;prior=filtered;
   wave[j]=val;
   amp[j]=u*env*Math.hypot(vl*.18,air*.195);
   const s=(1-r1)*noiseDiff+b1*s1-r1*r1*s2;
   const z=(1-r2)*noiseDiff+b2*z1-r2*r2*z2;
   s2=s1;s1=s;z2=z1;z1=z;
   noisy[j]=(s+.42*z)*noise[3]*fr*env;
  }
 }
 // Smooth the target energy over two pitch periods. Preserve release bursts separately.
 const power=new Float64Array(count+1),level=new Float64Array(count+1);
 for(let i=0;i<count;i++){power[i+1]=power[i]+wave[i]*wave[i];level[i+1]=level[i]+amp[i]*amp[i]}
 const radius=209;let vol=.1,peak=.01,hp=0;
 for(let i=0;i<count;i++){
  const l=Math.max(0,i-radius),r=Math.min(count,i+radius);
  const ideal=Math.sqrt((level[r]-level[l])/(power[r]-power[l]+.003));
  vol+=.029*(Math.min(1.55,ideal)-vol);
  let v=wave[i]*vol+noisy[i]*.73;
  hp+=.013*(v-hp);v=Math.tanh((v-hp)*1.35);
  wave[i]=v;peak=Math.max(peak,Math.abs(v));
 }
 const ratio=Math.min(.83/peak,2.0);
 for(let i=0;i<count;i++)wave[i]*=ratio;
 // Taper noise at the lips without losing final release energy.
 let last=0;
 for(let i=0;i<count;i++){
   let lp=.86*wave[i]+.14*last;last=lp;wave[i]=lp;
 }
 return {samples:wave,sampleRate:FS,spans:score.spans,seconds:count/FS};
}
root.HZVoice={render,makeScore,sampleRate:FS};
})(typeof globalThis==='object'?globalThis:this);
