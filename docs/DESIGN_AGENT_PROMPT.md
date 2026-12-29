# Design Agent Prompt

You are redesigning a mobile-first live investing strategy monitor for a private
read-only dashboard called `Momentum Live Strategy Monitor`.

Context:
- The app tracks multiple quantitative Indian equity strategy baskets.
- It is not a broker terminal and must not feel like a trading/order screen.
- Primary user opens it on mobile during the day and desktop after market close.
- Data is sensitive portfolio/recommendation data, so the design should feel
calm, private, and operational.

Available data:
- Strategy selector.
- Refreshed timestamp.
- Current basket metrics: basket return, P&L on Rs 5L, positions, known price
  weight, model P&L proxy, journal snapshot count.
- Current recommendation rows: symbol, company, action, kind, sector, target
  weight, recommendation price, CMP, return, quote source.
- Strategy basket comparison table.
- P&L panel: broker holdings value, unrealized P&L, realized P&L, model P&L
  fallback.
- Recent rebalance ledger.

Design goals:
- Mobile-first, information-dense, highly readable.
- Give the selected strategy one clear hero summary.
- Make positive/negative returns scannable without making the UI loud.
- Treat recommendation rows as compact mobile cards below 760px.
- Avoid marketing hero sections, decorative gradients, rounded bubble excess,
  or cute illustrations.
- Use simple system fonts or Inter/Source Sans. No ornate serif body text.
- Dark mode is fine, but use restrained contrast and accessible text sizes.

Deliverables:
- A revised information architecture.
- Desktop and mobile component hierarchy.
- CSS/token suggestions for spacing, colors, type scale, and table/card states.
- Empty/error/loading states.
- A small implementation note mapping the design to existing IDs:
  `#strategy`, `#metrics`, `#picks`, `#baskets`, `#pnl`, `#ledger`, `#notice`.

Hard constraints:
- No order placement UI.
- No alerts UI.
- No broker reconciliation workflow.
- Browser must never receive Groww credentials.
- The app must remain usable if Groww quotes fail and the backend falls back to
  cached EOD prices.

