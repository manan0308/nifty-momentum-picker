// Browser implementation of scripts.live.picker for private OHLCV files.
"use strict";
const mean = a => a.reduce((x,y)=>x+y,0) / a.length;
const sigma = (a, ddof=0) => {
  const m=mean(a);
  return Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/(a.length-ddof));
};
const median = values => {
  const sorted=values.slice().sort((a,b)=>a-b), n=sorted.length;
  return (sorted[(n-1)>>1]+sorted[n>>1])/2;
};
function pct(values,x) {
  let less=0, equal=0;
  for (const v of values) { if (v<x) less++; else if (v===x) equal++; }
  return 100*((less+(equal+1)/2)/values.length);
}
const friday = date => {
  const d=new Date(date+"T00:00:00Z");
  d.setUTCDate(d.getUTCDate()+(12-d.getUTCDay())%7);
  return d.toISOString().slice(0,10);
};
function parseBars(text) {
  const lines=text.trim().split(/\r?\n/);
  const split=line=>line.split(",").map(v=>v.trim().replace(/^"(.*)"$/,"$1"));
  const header=split(lines.shift().toLowerCase());
  const fields=["date","symbol","open","high","low","close","volume"];
  const cols=fields.map(f=>header.indexOf(f));
  if (cols.includes(-1)) throw Error("Missing columns. Use "+fields.join(", ")+".");
  const symbols=new Map(), days=new Set();
  for (const [index,line] of lines.entries()) {
    if (!line.trim()) continue;
    const raw=split(line), row=cols.map(i=>raw[i]);
    const [date,s,...num]=row, symbol=s?.toUpperCase();
    const [o,h,l,c,v]=num.map(Number);
    if (raw.length!==header.length || row.some(x=>!x) ||
        !/^\d{4}-\d{2}-\d{2}$/.test(date) || !Number.isFinite(Date.parse(date)) ||
        new Date(date).toISOString().slice(0,10)!==date ||
        !/^[A-Z0-9][A-Z0-9.&_-]{0,29}$/.test(symbol) ||
        ![o,h,l,c,v].every(Number.isFinite) || l<=0 || v<0 || h<Math.max(o,c) || l>Math.min(o,c))
      throw Error("Invalid date, symbol or daily bar on line "+(index+2)+".");
    if (!symbols.has(symbol)) symbols.set(symbol,new Map());
    const rows=symbols.get(symbol);
    if (rows.has(date)) throw Error("Repeated symbol and date on line "+(index+2)+".");
    rows.set(date,{date,o,h,l,c,v});
    days.add(date);
  }
  const sorted=Array.from(days).sort(), weeks=new Map();
  for (const d of sorted.slice(259)) weeks.set(friday(d),d);
  return {symbols, dates:Array.from(weeks.values()).slice(-53)};
}
function indicators(bars,dates,frames,symbol) {
  const close=[], vol=[], widths=[], atrs=[], ema=[], turns=[], changes=[];
  let atr=0, slow=0;
  for (const [i,b] of bars.entries()) {
    const {date,o,h,l,c,v}=b, last=i?close[i-1]:c;
    close.push(c); vol.push(v); turns.push(c*v); changes.push(c/last-1);
    ema.push(i ? ema[i-1]*19/21+c*2/21 : c);
    slow=i ? slow*199/201+c*2/201 : c;
    const tr=Math.max(h-l,Math.abs(h-last),Math.abs(l-last));
    atr=i<14 ? atr+tr/14 : (atr*13+tr)/14;
    atrs.push(100*atr/c);
    const period=close.slice(-20);
    widths.push(400*sigma(period)/mean(period));
    // A W-FRI close becomes available only on or after Friday.
    if (i<259 || !dates.has(date)) continue;
    const wick=(h-Math.max(o,c))/c*100;
    const width=widths[i]/median(widths.slice(-126)), emaPct=(c/ema[i]-1)*100;
    const slope=100*(ema[i]/ema[i-21]-1), momentum126=c/close[i-126]-1;
    const trend=c>=slow && momentum126>=0 && c/Math.max(...close.slice(-253,-1))>=0.7;
    const weekly=new Map();
    for(let j=0;j<=i;j++) if (bars[j].end<=date) weekly.set(bars[j].end,bars[j].c);
    let gain=0,loss=0,prev;
    for (const value of weekly.values()) {
      const delta=value-(prev??value);
      gain=(13*gain+Math.max(delta,0))/14;
      loss=(13*loss+Math.max(-delta,0))/14;
      prev=value;
    }
    const rsi=loss===0?100:100-100/(1+gain/loss);
    const score=3*trend+Number(sigma(changes.slice(-21),1)*Math.sqrt(252)*100<=58.5877)
      +Number(pct(atrs.slice(-126),atrs[i])<=80)+Number(width<=1.60743)
      +Number(slope<=15.5573)+Number(wick<=0.869223)+Number(emaPct<=5)
      +Number(rsi>=50&&rsi<=70);
    frames.get(date).push({symbol,c,score,rsi,trend,emaPct,volume:pct(vol.slice(-252),v),
      turnover:mean(turns.slice(-20)),r63:c/close[i-63]-1,r126:momentum126});
  }
}
function selectBaskets(frame,previous,old) {
  for (const key of ["turnover","r63","r126"]) {
    const values=frame.map(x=>x[key]);
    for (const x of frame) x[key+"Rank"]=pct(values,x[key]);
  }
  const rows=frame.filter(x=>x.trend);
  for(const x of rows) {
    x.score=x.score+Number(x.turnoverRank<=80)+x.r126Rank/100+x.r63Rank/200;
    x.anti=x.score+Number(x.volume<=70)+Number(x.r126Rank>=40&&x.r126Rank<=90)
      +0.6*(x.emaPct>=0&&x.emaPct<=12)-Number(x.r126Rank>95);
    x.breadth=2.5+0.45*x.score+x.turnoverRank*0.015+
      1.5*Math.max(0,1-Math.abs(x.r126Rank-80)/80)+x.r63Rank*0.005+
      0.6*(x.volume<=75)+0.4*(x.rsi>=45&&x.rsi<=75);
    x.change=old.has(x.symbol)?(x.c/old.get(x.symbol)-1)*100:0;
  }
  const alpha=(a,b)=>a<b?-1:a>b?1:0;
  const rank=(key,group=rows)=>group.slice()
    .sort((a,b)=>b[key]-a[key]||b.score-a.score||alpha(a.symbol,b.symbol)).map(x=>x.symbol);
  const base=rank("score"), picks={baseline_score_top10:base.slice(0,10)};
  const unique=arr=>[...new Set(arr)];
  const select=(list,n=10)=>unique([...list,...base]).slice(0,n);
  const kept=key=>base.filter(s=>previous[key]?.includes(s));
  const rotate=key=>select(kept(key).slice(0,7));
  picks.rotate3_score=rotate("rotate3_score");
  picks.anti_chase_fresh=select(rank("anti",rows.filter(x=>x.volume<=70)));
  const core=select(kept("core6_score_sat4_anti").slice(0,4),6);
  picks.core6_score_sat4_anti=select([...core,...rank("anti")]);
  picks.adaptive_breadth=rows.length/frame.length<0.48 || median(frame.map(x=>x.r63))<0 ?
    rank("breadth").slice(0,10):rotate("adaptive_breadth");
  for (const [key,threshold,cap] of [["winner_trail_10_cap2",10,2],["winner_trail_40_cap1",40,1]]) {
    const winners=rows.filter(x=>previous[key]?.includes(x.symbol)&&x.emaPct>=0&&x.change>=threshold)
      .sort((a,b)=>b.change-a.change||previous[key].indexOf(a.symbol)-previous[key].indexOf(b.symbol))
      .slice(0,cap).map(x=>x.symbol);
    picks[key]=select(unique([...winners,...kept(key)]).slice(0,7));
  }
  function consensus(n) {
    const votes=new Map();
    for(const key of ["rotate3_score","adaptive_breadth","core6_score_sat4_anti","anti_chase_fresh","winner_trail_10_cap2"])
      picks[key].slice(0,n).forEach((s,i)=>votes.set(s,[...(votes.get(s)||[]),i+1]));
    return [...votes.keys()].sort((a,b)=>{
      const r=votes.get(a),s=votes.get(b);
      return s.length-r.length||mean(r)-mean(s)||Math.min(...r)-Math.min(...s)||alpha(a,b);
    }).slice(0,10);
  }
  // When fewer than ten have enough votes, the Python engine fills by votes.
  picks.consensus5_votes_top10=consensus(10);
  picks.consensus5_min2_fill=picks.consensus5_min3_fill=picks.consensus5_votes_top10;
  picks.consensus5_top3each=consensus(3);
  const metrics=Object.fromEntries(rows.map(x=>[x.symbol,{
    controlled_score:x.score,xrank_ret_63d_pct:x.r63Rank,xrank_ret_126d_pct:x.r126Rank,
  }]));
  return {members:null,covered:frame.length,passed:rows.length,baskets:picks,metrics};
}
function screenCSV(text) {
  const {symbols,dates}=parseBars(text);
  const wanted=new Set(dates), frames=new Map(dates.map(d=>[d,[]]));
  for(const [symbol,map] of symbols) {
    const bars=[...map.values()].sort((a,b)=>a.date<b.date?-1:1);
    if (bars.length<260) continue;
    for(const bar of bars) bar.end=friday(bar.date);
    indicators(bars,wanted,frames,symbol);
  }
  let last={},old=new Map();
  const weeks=[];
  for(const [date,rows] of frames) {
    if (!rows.length) continue;
    const screen=selectBaskets(rows,last,old);
    weeks.push({date,...screen});
    last=screen.baskets; old=new Map(rows.map(x=>[x.symbol,x.c]));
  }
  if (!weeks.length) throw Error("Include at least 260 daily bars for a symbol with a bar on the screening date.");
  return {release:null,weeks};
}

// Keep larger CSV imports off the page's main thread when hosted over HTTP.
if (typeof WorkerGlobalScope!=="undefined" && self instanceof WorkerGlobalScope) {
  self.onmessage=event=>{
    try { self.postMessage({result:screenCSV(event.data)}); }
    catch(error) { self.postMessage({error:error.message}); }
  };
}
