"use strict";
const rules={
  rotate3_score:["Conviction rotation 7/3","Retain up to seven qualifying holdings and fill the remaining slots by score. A previous holding may qualify again."],
  baseline_score_top10:["Fresh top 10","Take the ten highest base scores among stocks that pass the trend filter. All ten slots reopen each week."],
  anti_chase_fresh:["Anti-chase","Favour steady movers with moderate volume and momentum. Fill vacancies by base score."],
  core6_score_sat4_anti:["Core and satellite","Keep up to four high-ranking holdings, fill the six-stock core by base score and add four anti-chase selections."],
  adaptive_breadth:["Adaptive breadth","Use a liquidity-aware ranking if fewer than 48% pass the trend filter or the median 63-day return is negative. Otherwise use 7/3 rotation."],
  winner_trail_10_cap2:["Winner trail · 10%","Prioritise up to two previous holdings that gained at least 10% over the last week and remain above their 20-day exponential average. Then rotate."],
  winner_trail_40_cap1:["Winner trail · 40%","Prioritise one qualifying holding that gained at least 40% in the previous week and remains above its 20-day exponential average."],
  consensus5_votes_top10:["Consensus · votes","Rank stocks by how many of five strategies selected them. Break ties by average position, best position and then symbol."],
  consensus5_min2_fill:["Consensus · two votes","Prioritise stocks with two or more votes and fill remaining slots by vote count."],
  consensus5_min3_fill:["Consensus · three votes","Prioritise stocks with three or more votes and fill remaining slots by vote count."],
  consensus5_top3each:["Consensus · top three","Count only the first three selections from each of five baskets. The combined list may have fewer than ten stocks."]
};
const $=id=>document.getElementById(id);
const label=d=>new Date(d+"T00:00:00Z").toLocaleDateString("en-GB",{day:"numeric",month:"short",year:"numeric",timeZone:"UTC"});
const set=(id,value)=>$(id).textContent=value;
let data, index, downloadRows;
for (const [key,[title]] of Object.entries(rules)) {
  $("strategy").add(new Option(title,key));
  $("compare").add(new Option(title,key));
}
$("compare").value="baseline_score_top10";
function loadData(next) {
  data=next; index=data.weeks.length-1;
  $("date").replaceChildren();
  data.weeks.forEach((week,i)=>$("date").add(new Option(label(week.date),i),0));
  $("reset").hidden=data===ARCHIVE;
  set("source",data.release?"Historical archive · through "+label(data.weeks.at(-1).date):"Custom universe · local data");
  set("title",data.release?"Nifty 500 selections":"Your weekly selections");
  set("method",data.release?
    "Each screen uses the Nifty 500 membership reconstructed for that week. Short histories, missing prices and unresolved corporate actions can keep a stock out of the rankings."+
    (data.extension?" The August 2026 release was extended with "+data.extension.sessions+" NSE trading sessions through "+label(data.extension.through)+". I also restored two missing Budget trading sessions on 1 February 2025 and 1 February 2026. Prices reflect splits and bonuses. In the latest week, 10 stocks had fewer than 260 observations and three REITs traded outside the eligible equity series.": ""):
    "This screen uses the symbols and adjusted daily bars in the imported file. It does not check index membership or adjust for corporate actions. The last week may be incomplete.");
  render();
}
function go(i){index=Math.max(0,Math.min(data.weeks.length-1,i));render();}
function overlap(a,b){return a.filter(x=>b.includes(x)).length;}
function render(){
  const week=data.weeks[index], a=$("strategy").value, b=$("compare").value;
  const picks=week.baskets[a], other=week.baskets[b];
  const previous=(data.weeks[index-1]?.baskets[a]||[]).map(s=>week.renames?.[s]||s);
  const kept=overlap(picks,previous), removed=previous.filter(x=>!picks.includes(x));
  $("date").value=String(index); $("older").disabled=!index; $("newer").disabled=index===data.weeks.length-1;
  set("coverage",week.covered+(week.members?" of "+week.members:"")+" stocks scored · "+week.passed+" passed the trend filter");
  set("description",rules[a][1]);
  set("selection",picks.length+" selected · "+label(week.date));
  set("changes",index ? kept+" kept · "+(picks.length-kept)+" new":"Initial basket");
  set("removed",index?"Left this week · "+(removed.join(", ")||"None"):"Selections begin in this week.");
  $("rows").replaceChildren();
  downloadRows=[["date","universe","strategy","position","symbol","status","percentile_63d","percentile_126d","base_score","comparison_strategy","comparison_position"]];
  function addDownload(symbol,position) {
    const metric=week.metrics[symbol], j=other.indexOf(symbol);
    const status=!position?"Comparison only":!index?"Initial":previous.includes(symbol)?"Kept":"New";
    const values=[metric.xrank_ret_63d_pct,metric.xrank_ret_126d_pct,metric.controlled_score];
    downloadRows.push([week.date,data.release?"Nifty 500 historical":"Custom",a,position,symbol,status,...values.map(n=>n.toFixed(2)),b,j<0?"":j+1]);
    if(!position)return;
    const row=$("rows").insertRow();
    for(const val of [position,symbol,status]){
      const cell=row.insertCell();
      cell.textContent=val;
      if(val==="New")cell.className="new";
    }
    const badge=document.createElement("span");
    badge.className="status"+(status==="New"?" new":"");
    badge.textContent=status;
    row.cells[1].append(badge);
    for(const value of values.slice(0,2)){
      const wrap=document.createElement("div"), bar=document.createElement("span");
      wrap.className="rank";bar.className="bar";bar.style.setProperty("--rank",value+"%");
      wrap.append(bar,value.toFixed(1));row.insertCell().append(wrap);
    }
    row.insertCell().textContent=metric.controlled_score.toFixed(2);
  }
  picks.forEach((s,i)=>addDownload(s,i+1));
  if(!picks.length){
    const row=$("rows").insertRow();
    row.insertCell();
    const cell=row.insertCell();cell.colSpan=5;cell.textContent="No symbols passed the filter.";
  }
  const common=overlap(picks,other);
  set("overlap",common+(common===1?" name":" names")+" in common");
  set("showOverlap","Overlap · "+common);
  set("other",rules[b][0]); set("otherRule",rules[b][1]);
  $("comparison").replaceChildren();
  for(const s of other){
    const item=document.createElement("li"), note=document.createElement("span");
    const shared=picks.includes(s);
    if(shared) item.className="shared"; else addDownload(s,"");
    note.textContent=shared?"Shared":"Only here";
    item.append(s,note);$("comparison").append(item);
  }
  drawOverlap();
}
function drawOverlap(){
  const chart=$("chart"), width=chart.clientWidth;
  if(!width)return;
  const a=$("strategy").value, b=$("compare").value;
  // Keep every week large enough to select with a thumb.
  const count=Math.min(13,Math.max(1,Math.floor((width+4)/52)));
  const start=Math.max(0,index-count+1);
  $("chart").replaceChildren();
  for(let i=start;i<=index;i++){
    const w=data.weeks[i], n=overlap(w.baskets[a],w.baskets[b]);
    const col=document.createElement("button");
    const bar=document.createElement("span");
    bar.style.setProperty("--height",(n*10)+"%");
    bar.textContent=n;
    const stamp=label(w.date).split(" ");
    col.append(bar,stamp[0]+" "+stamp[1].slice(0,3));
    col.title=label(w.date)+" · "+n+" shared";
    col.setAttribute("aria-label",col.title);
    col.setAttribute("aria-pressed",String(i===index));
    col.addEventListener("click",()=>{
      go(i);
      chart.lastElementChild.focus({preventScroll:true});
    });
    col.onkeydown=event=>{
      if(!["ArrowLeft","ArrowRight","Home","End"].includes(event.key))return;
      event.preventDefault();
      const target={ArrowLeft:col.previousElementSibling,ArrowRight:col.nextElementSibling,
                    Home:chart.firstElementChild,End:chart.lastElementChild}[event.key];
      if(target)target.focus();
    };
    $("chart").append(col);
  }
}
new ResizeObserver(()=>{
  if(data)drawOverlap();
}).observe($("chart"));
function view(section){
  document.querySelector(".layout").dataset.view=section;
  $("showPicks").setAttribute("aria-pressed",String(section==="picks"));
  $("showOverlap").setAttribute("aria-pressed",String(section==="baskets"));
  if(section==="baskets")drawOverlap();
}
$("showPicks").onclick=()=>view("picks");
$("showOverlap").onclick=()=>view("baskets");
let lastPair=[$("strategy").value,$("compare").value];
for(const [pos,id] of ["strategy","compare"].entries()){
  $(id).onchange=()=>{
    if($("strategy").value===$("compare").value)
      $(pos===0?"compare":"strategy").value=lastPair[pos];
    lastPair=[$("strategy").value,$("compare").value];
    render();
  };
}
$("date").onchange=e=>go(+e.target.value);
$("older").onclick=()=>go(index-1);
$("newer").onclick=()=>go(index+1);
$("export").onclick=()=>{
  const body=downloadRows.map(row=>row.join(",")).join("\r\n");
  const href=URL.createObjectURL(new Blob([body],{type:"text/csv;charset=utf-8"}));
  const link=document.createElement("a");
  link.href=href;link.download="momentum-"+data.weeks[index].date+"-"+$("strategy").value+".csv";
  link.click();setTimeout(()=>URL.revokeObjectURL(href),1000);
};
function showFile(open){
  $("fileInfo").hidden=!open;
  $("import").setAttribute("aria-expanded",String(open));
  if(open)$("csv").focus();
  else if(!$("import").disabled)$("import").focus();
}
$("import").onclick=()=>showFile($("fileInfo").hidden);
document.addEventListener("keydown",event=>{
  if(event.key==="Escape"&&!$("fileInfo").hidden&&!$("import").disabled)showFile(false);
});
$("reset").onclick=()=>{loadData(ARCHIVE);set("message","");showFile(false);};
function processFile(text){
  if (location.protocol==="file:" || typeof Worker==="undefined") return screenCSV(text);
  return new Promise((resolve,reject)=>{
    const worker=new Worker("./engine.js");
    worker.onmessage=event=>{
      worker.terminate();
      if(event.data.error) reject(Error(event.data.error));
      else resolve(event.data.result);
    };
    worker.onerror=()=>{
      worker.terminate();
      reject(Error("The local calculation could not start. Reload and try again."));
    };
    worker.postMessage(text);
  });
}
$("csv").onchange=async event=>{
  const file=event.target.files[0];if(!file)return;
  try {
    if(file.size>40*1024*1024)throw Error("Select a CSV smaller than 40 MB.");
    set("message","Calculating scores locally…");
    $("csv").disabled=$("reset").disabled=$("import").disabled=true;
    const text=await file.text();
    await new Promise(done=>setTimeout(done,30));
    const next=await processFile(text);
    loadData(next);showFile(false);set("message","");$("date").focus();
  }catch(error){
    set("message",error.message+" The existing screen is unchanged.");
  }finally{
    $("csv").disabled=$("reset").disabled=$("import").disabled=false;$("csv").value="";
    if(!$("fileInfo").hidden)$("csv").focus();
  }
};
loadData(ARCHIVE);
