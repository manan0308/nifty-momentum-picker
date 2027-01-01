// Only the reviewed historical archive has a matching benchmark and fee ledger.
// A private CSV is never used for, or mixed with, these comparisons.
(() => {
  "use strict";
  const {capital, through, windows} = PERFORMANCE;
  if (through !== ARCHIVE.weeks.at(-1).date ||
      Object.values(windows).some(w => w.rows.length !== Object.keys(rules).length ||
        !w.rows.every(r => Object.hasOwn(rules, r.strategy)))) {
    $("returnsLink").hidden = true;
    return;
  }
  const pct = n => signed(n) + "%";
  const signed = n => (n > 0 ? "+" : n < 0 ? "−" : "") + Math.abs(n).toFixed(2);
  const rupees = n => "₹" + Math.round(n).toLocaleString("en-IN");
  const gap = x => Math.abs(x).toFixed(2) + " pp";
  const text = (tag, value) => {
    const el = document.createElement(tag);
    el.textContent = value;
    return el;
  };
  let period = 6, key;
  const change = m => {
    const hash = "#returns-" + m + "m";
    if (location.hash !== hash) {
      history.replaceState(null, "", hash);
      show();
    }
  };
  const onResult = () => /^#returns-(6|12)m$/.test(location.hash);
  function show() {
    const active = onResult();
    $("weeklyView").hidden = $("pickActions").hidden = active;
    $("returnsView").hidden = $("resultsCsv").hidden = !active;
    $("weeklyLink").toggleAttribute("aria-current", !active);
    $("returnsLink").toggleAttribute("aria-current", active);
    $(active ? "returnsLink" : "weeklyLink").setAttribute("aria-current", "page");
    if (!active) {
      drawOverlap();
      return;
    }
    period = location.hash === "#returns-12m" ? 12 : 6;
    $("returnsLink").href = location.hash;
    for (const m of [6, 12]) $("rank"+m).setAttribute("aria-pressed", String(period === m));
    const w = windows[period];
    set("periodLabel", label(w.dates[0]) + " – " + label(through) + " · Backtest");
    const ahead = w.rows.filter(r => r.excess > 0).length;
    set("summaryText", (data === ARCHIVE ? "" : "These results use the built-in archive. ") +
        (ahead === 1 ? "Only one of the 11 strategies" : ahead + " of 11 strategies") +
        " beat the Nifty 500 after trading costs. The index returned " + pct(w.benchmark.net) + ".");
    set("rulesIntro", w.dates.length + " trading sessions. The opening basket comes from " +
        label(w.firstSignal) + ". There were " + (w.purchases - 1) + " weekly rebalances before the final sale.");
    $("referenceRow").replaceChildren(makeRow(w.benchmark, true));
    $("rankList").replaceChildren(...w.rows.map(r => makeRow(r, false)));
    select(w.rows.find(r => r.strategy === key) || w.rows[0]);
  }
  function makeRow(row, index) {
    const tr = document.createElement("tr");
    const name = document.createElement("th");
    name.scope = "row";
    if (index) {
      name.textContent = "Nifty 500";
    } else {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.rule = row.strategy;
      button.setAttribute("aria-controls", "detail");
      button.append(text("span", row.rank), text("span", rules[row.strategy][0]));
      button.onclick = () => {
        select(row);
        if (matchMedia("(max-width:900px)").matches) {
          $("rowName").tabIndex = -1;
          $("rowName").focus({preventScroll:true});
          $("detail").scrollIntoView({block:"start"});
        }
      };
      name.append(button);
    }
    tr.append(name, text("td", pct(row.net)), text("td", index ? "—" : signed(row.excess)), text("td", pct(row.drawdown)));
    return tr;
  }
  function select(row) {
    key = row.strategy;
    const w = windows[period];
    for (const b of $("rankList").querySelectorAll("button")) {
      b.setAttribute("aria-pressed", String(b.dataset.rule === key));
    }
    set("rowRank", "Rank " + row.rank + " · " + period + " months");
    set("rowName", rules[key][0]);
    set("rowNet", "Net " + pct(row.net));
    set("indexNet", "Nifty 500 " + pct(w.benchmark.net));
    draw(w, row);
    const facts = [
      ["Before costs", pct(row.gross)], ["Trading costs", rupees(row.cost)],
      ["Return after costs", pct(row.net)], ["₹5 lakh became", rupees(row.nav.at(-1))]
    ];
    $("breakdown").replaceChildren(...facts.map(([name, amount]) => {
      const line = document.createElement("div");
      line.append(text("span", name), text("strong", amount));
      return line;
    }));
    set("dropNote", "The worst fall was " + Math.abs(row.drawdown).toFixed(2) +
        "% from " + label(row.peak) + " to " + label(row.low) + ". " +
        "It finished " + gap(row.excess) + (row.excess > 0 ? " ahead of" : " behind") + " the Nifty 500.");
    $("openWeekly").hidden = data !== ARCHIVE;
  }
  function draw(w, row) {
    const svg = $("growthPath");
    svg.replaceChildren();
    const add = (tag, attrs, label) => {
      const node = document.createElementNS(svg.namespaceURI, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      if (label !== undefined) node.textContent = label;
      svg.append(node);
    };
    svg.setAttribute("aria-label", rules[row.strategy][0] + " cumulative return " + pct(row.net) +
        " after fees, versus Nifty 500 " + pct(w.benchmark.net));
    const lines = [w.benchmark, row].map(a => a.nav.map(n => 100 * (n / capital - 1)));
    const high = Math.max(5, 5 * Math.ceil(Math.max(...lines.flat()) / 5));
    const low = Math.min(-5, 5 * Math.floor(Math.min(...lines.flat()) / 5));
    const y = v => 14 + 134 * (high - v) / (high - low);
    const x = i => 36 + 291 * i / (w.dates.length - 1);
    for (const a of [high, 0, low]) {
      add("path", {d:"M36 " + y(a) + "H327",class:a ? "gridline" : "zero"});
      add("text", {x:29,y:y(a)+4,"text-anchor":"end"}, a + "%");
    }
    for (const [n, line] of lines.entries()) {
      const cls = n ? "series" : "index";
      const d = line.map((v, i) => (i ? "L" : "M") + x(i).toFixed(2) + " " + y(v).toFixed(2)).join("");
      add("path", {d,class:cls});
      add("circle", {cx:327,cy:y(line.at(-1)),r:3,class:cls});
    }
    for (const [i,anchor] of [[0,"start"],[w.dates.length - 1,"end"]]) {
      add("text", {x:x(i),y:170,"text-anchor":anchor}, label(w.dates[i]));
    }
  }
  function download() {
    const w = windows[period];
    const lines = [
      ["rank","strategy","from","through","gross_pct","cost_inr","net_pct","vs_nifty500_pp",
        "max_drawdown_pct","peak","trough","starting_inr","ending_inr"],
      ...w.rows.map(r => [r.rank, rules[r.strategy][0], w.dates[0], through, r.gross, r.cost,
        r.net, r.excess, r.drawdown, r.peak, r.low, capital, r.nav.at(-1)]),
      ["","Nifty 500 price index",w.dates[0],through,w.benchmark.net,0,w.benchmark.net,0,
        w.benchmark.drawdown,w.benchmark.peak,w.benchmark.low,capital,w.benchmark.nav.at(-1)]
    ];
    const href = URL.createObjectURL(new Blob(["\uFEFF", lines.map(r => r.join(",")).join("\r\n")],
      {type:"text/csv;charset=utf-8"}));
    const a = document.createElement("a");
    a.href = href;
    a.download = "momentum-" + period + "m-" + through + ".csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(href), 1000);
  }
  $("resultsCsv").onclick = download;
  $("rank6").onclick = () => change(6);
  $("rank12").onclick = () => change(12);
  $("openWeekly").onclick = () => {
    if (data !== ARCHIVE) return;
    $("strategy").value = key;
    $("strategy").dispatchEvent(new Event("change"));
    location.hash = "weekly";
    window.scrollTo(0, 0);
  };
  window.addEventListener("hashchange", show);
  show();
})();
