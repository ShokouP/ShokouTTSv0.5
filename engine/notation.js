/* Historical Linguistics Lab. Explicitly opt in to each notation, never auto-guess. */
/* SPDX-License-Identifier: LicenseRef-MITNC-1.0 */
(function(root){
'use strict';
const name=['国际音标','王力系','郑张尚芳','许思莱 OCM','白一平、沙加尔','李方桂','白一平 1992 系','许思莱后汉音','许氏混编','周法高','金理新','斯塔罗斯金·晚期上古','斯塔罗斯金·诗经韵脚'];
const vows='aeiouɑɐɛɔɨɯəɤʉyøœɪʊæɜʌɒ';
const consonants='pbtdkgɡcɟqɢʔʈɖmnŋɲɳɴɱʋfvszʃʒʂʐɕʑχʁxɣhɦɬɮβɸθðħʕçʝlrwjɥɰɹɾɻʎɭ';
const extras='ʰʱʷʲˤː̥̠̊̃';
const acute={'á':'a','é':'e','ó':'o','í':'i','ú':'u','ə́':'ə'};
const cap={'â':'a','ê':'e','î':'i','ô':'o','û':'u','ə̂':'ə'};
const lhan={'ś':'ɕ','ź':'ʑ','ṣ':'ʂ','ẓ':'ʐ','ḍ':'ɖ','ṭ':'ʈ','ṇ':'ɳ','ń':'ɲ'};
function parse(sys,raw,flag=''){
 sys=+sys; raw=String(raw||'');flag=String(flag||'');
 const result={sys,raw,ok:false,label:name[sys],notes:[],partial:false,uncertain:false};
 const note=x=>{if(!result.notes.includes(x))result.notes.push(x)};
 const no=why=>Object.assign(result,{why});
 if(!name[sys]||!Number.isInteger(sys))return no('未指定音系');
 if(!raw||raw.length>68)return no('请给出单个清晰的拟式');
 let s=raw.trim().normalize('NFC').replace(/^\*/,'');
 if(/[ⓧⓍ]/.test(flag))return no('原作者标明此式有误，暂不演示');
 if(/Ⓛ/.test(flag))note('原资料将此项列为后世拟音。');
 if(/❓|[?？]$/.test(s)){result.uncertain=true;note('原式带有存疑标记。');s=s.replace(/(?:❓\uFE0F?|[?？])$/,'')}
 if(/[|/、,，;；\s]/.test(s))return no('多个候选音值或附注尚未厘清');
 if(sys===0&&s.startsWith('[')&&s.endsWith(']'))s=s.slice(1,-1);
 if(sys===0&&/[()[\]<>]/.test(s))return no('请用明确的音标串，不要输入可选段');
 if(sys===4&&s.includes('h'))return no('该式的 h 记号需核对');
 if(sys===2&&(/ʀ/.test(s)||/[^rl]'/.test(s)||s.endsWith("'")))return no('特殊撇号或颤音记法待核');
 if(sys===1&&/ʅ/.test(s))return no('特殊元音暂未建模');
 if(/[⁽⁾]/.test(s))s=s.replace(/⁽/g,'(').replace(/⁾/g,')');
 const pair={'(':')','[':']','<':'>'},stack=[];
 for(let a of s){
  if(pair[a])stack.push(pair[a]);
  else if(')]>'.includes(a)&&stack.pop()!==a)return no('标记未配对');
 }
 if(stack.length)return no('标记未配对');
 if(s.includes('(')){s=s.replace(/\([^()]*\)/gu,'');note('圆括号内的可选成分从略。');result.uncertain=true}
 if(s.includes('[')){s=s.replace(/[\[\]]/g,'');note('暂按方括号内的拟值演示，音段身份仍有疑问。');result.uncertain=true}
 if(s.includes('<r>')){s=s.replace(/<r>/g,'r');note('保留中缀 r。')}
 if(s.includes('C')&&[3,4,6].includes(sys)){
  const q=s.replace(/^C(?:ə)?[.-]/,'');
  if(q===s)return no('未知辅音的位置不明确');
  s=q;result.partial=true;note('未知的前辅音或弱音节已略去，仅演示余下部分。')
 }
 if(sys===1){
  if(s.startsWith('0')){s=s.slice(1);note('0 表示零声母。')}
  if(s.includes('ǐ')){s=s.replace(/ǐ/g,'j');note('ǐ 按短介音 [j] 处理。')}
  s=s.replace(/ｐ/g,'p');
 }
 if(/[ȶȡȵ]/.test(s)){s=s.replace(/ȶ/g,'c').replace(/ȡ/g,'ɟ').replace(/ȵ/g,'ɲ');note('舌面音 ȶ、ȡ、ȵ 分别以 [c ɟ ɲ] 近似。')}
 if(sys===2){
  if(s.includes("'")){s=s.replace(/([lr])'/g,'d$1');note('带撇号的流音以短暂闭塞后接流音演示。')}
  if(s.includes('·')){s=s.replace(/·/g,'');note('分隔号两侧连读，未另加完整元音。')}
 }
 if(sys===3||sys===8){
  if(/[âêîôû]|ə̂/.test(s)){s=s.replace(/[âêîôû]|ə̂/g,c=>cap[c]);note('元音上的帽号标示 A 类，本次不另赋长短或音高。')}
  if(sys===3){
   s=s.replace(/(ts|[ptk])h/g,'$1ʰ');
   const i=s.search(/[aeiouə]/);
   if(i!==-1){
    let h=s.slice(0,i),f=s.slice(i),base=h;
    h=h.replace(/h([mnlŋ])|([lrnŋm])h/g,(_,l,r)=>(l||r)+'̥');
    if(base!==h)note('响音旁的 h 按清化处理。');
    s=h+f;
   }
  }
  if(/h$/.test(s))note('末尾 h 作弱喉擦音演示，具体实现仍有讨论。');
 }
 if(sys===4){
  if(s.includes('Nə')){s=s.replace(/Nə/g,'nə');note('弱音节 Nə 暂用 [nə] 近似。')}
  s=s.replace(/N(?=[.-])/g,(_,i,all)=>{
   let c=all[i+2];
   note('N 暂取随后一辅音部位的鼻音。');
   if(/[pmb]/.test(c))return 'm';if(/[kgŋ]/.test(c))return 'ŋ';if(/[qɢ]/.test(c))return 'ɴ';if(/[tdsnzlrcj]/.test(c))return 'n';return 'N'
  });
  if(/[AS]/.test(s)){s=s.replace(/A/g,'a').replace(/S/g,'s');note('大写 A、S 的未解区别未单独表现，暂取 [a]、[s]。');result.uncertain=true}
  if(s.includes('.'))note('音节分界不自动插入元音。');
 }
 if(sys===5){
  if(/[xh]$/.test(s)){s=s.slice(0,-1);note('词尾 x、h 依此栏的调类记法略去，未指定调值。')}
 }
 if(sys===6){s=s.replace(/(ts|[ptk])h/g,'$1ʰ')}
 if(sys===7){
  s=s.replace(/[śźṣẓḍṭṇń]/g,c=>lhan[c]);
  if(/[ᴮᶜ]$/.test(s)){s=s.slice(0,-1);note('B、C 标示调类，未据此指定声调。')}
 }
 if(sys===10)s=s.replace(/([ptkcq])h/g,'$1ʰ');
 if(sys===11||sys===12){
  if(/[áéíóú]|ə́/.test(s)){s=s.replace(/[áéíóú]|ə́/g,c=>acute[c]);note('不另赋重音记号以声调曲线。')}
 }
 if(s.includes('ˤ'))note('咽化用改变邻近元音的共振峰近似。');
 let parts=[],joined=false;
 s=s.replace(/ɡ/g,'g').replace(/̊/g,'̥').replace(/͡/g,'').replace(/͜/g,'');
 for(let a of s){
  const prev=parts[parts.length-1];
  if(a==='.'||a==='-'){if(!prev||joined)return no('边界不完整');joined=true;continue}
  if(extras.includes(a)){
   if(!prev||joined||(prev.mods||'').includes(a))return no('附标没有对应的音段');
   if(prev.v?!'ː̠̃'.includes(a):'ː̃'.includes(a))return no('此处的附标尚未支持');
   prev.mods+=a;continue
  }
  if(!vows.includes(a)&&!consonants.includes(a))return no('尚未解释符号 '+a);
  parts.push({c:a,mods:'',v:vows.includes(a),sep:joined});joined=false
 }
 if(joined||!parts.length||parts.length>18)return no('请拆为单个音节或词根');
 let nuclei=parts.filter(p=>p.v);
 if(!nuclei.length||nuclei.length>4)return no('不能可靠定位元音');
 const main=parts.findIndex(q=>q.v&&q.c!=='ə');
 let first=parts.findIndex(q=>q.v);
 if(parts[first].c==='ə'&&main>first+1)first=main;
 else if(parts[first].c==='ə'&&nuclei.length>1&&parts[first+1]&&!parts[first+1].v)first=parts.lastIndexOf(nuclei[nuclei.length-1]);
 for(let i=0;i<parts.length;i++){
  const p=parts[i],b=parts[i+1],prev=parts[i-1];
  if(p.v&&i<first)p.weak=true;
  if(!p.v&&b&&!b.sep&&['ts','dz','tɕ','dʑ','tʃ','dʒ','ʈʂ','ɖʐ'].includes(p.c+b.c)){p.aff=true;b.aff=true}
  if(i>first&&!p.v&&(!b||!b.v))p.final=true;
 }
 result.ipa=parts.map(p=>p.c.replace('g','ɡ')+p.mods).join('');
 return Object.assign(result,{ok:true,parts,first});
}
root.HZNotation={parse,name,vows};
})(typeof globalThis==='object'?globalThis:this);

