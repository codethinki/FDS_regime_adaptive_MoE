#import "layout.typ": *
#import "@preview/typart:0.3.0" as ta

#show: kit-slides.with(
  title: [Regime-Adaptive Mixture of Experts],
  subtitle: [Explicit vs. implicit routing for portfolio policies -- intermediate presentation],
  authors: ("Lukas Thomann", "Santiago Tawata"),
  date: [December 2026],
  institute: [Financial Data Science],
)

// Diagrams in KIT colours.
#ta.typart-theme(
  palette: (kit-green30, kit-blue30, kit-yellow30, kit-red30, kit-green50),
  accent: kit-green,
  shadow: false,
)
#let expert = ta.node.with(fill: kit-green30)
#let explicit = kit-green50
#let implicit = kit-blue50

== Big MoE

#align(center, text(size: 0.85em, ta.flowchart(
  gap: 1.6em,
  ta.node("x", (0, 1), [Market signals \ $x_t$ of day $t$]),
  expert("e0", (1, 0), [Expert 1 $pi_1$]),
  expert("e1", (1, 1), [Expert 2 $pi_2$]),
  expert("e2", (1, 2), [Expert 3 $pi_3$]),
  ta.node("r", (2, 2), [Router $g$], shape: "pill", fill: explicit),
  ta.node("mix", (2, 1), [Portfolio \ $w_t = sum_k g_k thin pi_k (x_t)$], fill: kit-yellow30),
  ta.node("ret", (3, 1), [Return \ of day $t + 1$]),
  ta.edge("x", "e0", "mix"),
  ta.edge("x", "e1", "mix"),
  ta.edge("x", "e2", "mix"),
  ta.edge("r", "mix", label: [weights]),
  ta.edge("mix", "ret"),
)))

#grid(
  columns: (1fr, 1fr),
  gutter: 1.4em,
  [
    *Questions*: 
    - Can *soft-routed MoE* outperform a single model trained across all regimes?
    - Does *explicit regime detection* improve routing compared to a *learned gate*?
  ],
  [
    
    - The router only decides *how much each expert counts*
    - Generate the *optimal portfolio allocations* using  a mixture of experts architecture.
    - "Big" architecture of Willi(2024): *every expert is a full policy network*
  ],
)

== Theory: explicit vs. implicit regimes / ways of routing

#ta.cards(columns: 3)[
  / Explicit, Hard routing: Selects the expert associated with the most likely market regime. #ta.fill(explicit)
  / Explicit, Soft routing: It combines the predictions of all experts according to their probabilities. #ta.fill(explicit)
  / Implicit, Learned gate: The gatting network receives financial markets features and learns how to distribute weights among experts. #ta.fill(implicit)
]

#v(0.6em)
#grid(
  columns: (1fr, 1fr),
  gutter: 1.2em,
  [
    *Regime models* (fit on the S&P 500, causal online)
    - *HMM*: Gaussian hidden Markov model on daily returns
  ],
  [
    - *Explicit routing*: The model explicitly identifies the market regime using an HMM. 

    - *Implicit routing*: The model does not explicitly identify market regimes. A learned neural gate discovers patterns directly from financial features and assigns weights to the experts.
  ],
)

== Setup

#align(center)[
  *Objective:* #h(0.5em)
  $max space overline(r) - A/2 sigma^2 , quad r_t = w_t^top R_(t+1) - c norm(w_t - w_(t-1))_1 , quad A = 10, space c = 10 "bps"$
]
#v(0.3em)
#grid(
  columns: (1.15fr, 1fr),
  gutter: 2em,
  [
    *Expert $pi_k$* (3 of them)
    #align(center, text(size: 0.75em, ta.network(node-radius: 0.45em, gap: (5.5em, 0.3em), max-nodes: 6)[
      / 16: Inputs
      / 16: Hidden (ReLU)
      / 5: Softmax
    ]))
    - *Traded:* TLT, DBC, VNQ, IXN, cash (BIL)
    - *Inputs* (16, e.g.):
      - S&P 500: momentum, volatility, drawdown
      - Each ETF: momentum, S&P 500 correlation
      - Market: VIX, average correlation
  ],
  [
    *Router $g_t$*
    - *HMM*: 3 states on S&P 500 returns
      - Soft: state probabilities
      - Hard: most likely state
    - *Learned gate*: 16 $->$ 16 $->$ 3, softmax
    - *Baselines*: one network, uniform, 1/N
  ],
)

== Results: out of sample, 2017 -- Aug 2024

#image("figures/wealth.svg", width: 100%)
#v(-0.6em)
#text(size: 0.65em, fill: luma(40%))[
  Growth of 1 after costs; each year traded by models trained on all years before it (from 2008); 5 seeds; S&P 500 without dividends
]
#v(-0.3em)
#align(center, text(size: 0.85em, table(
  columns: 3,
  stroke: none,
  inset: (x: 0.8em, y: 0.25em),
  align: (left, right, right),
  table.hline(stroke: 0.5pt),
  table.header([*Paired t-test, daily returns*], [*$Delta$ Sharpe*], [*p*]),
  table.hline(stroke: 0.3pt),
  [HMM soft vs. one network], [+0.03], [0.64],
  [HMM soft vs. HMM hard], [+0.08], [0.65],
  [Learned gate vs. 1/N], [+0.07], [0.31],
  table.hline(stroke: 0.5pt),
)))

== Looking forward

- *Too little data*
  - More history
  - Data simulation
- *Swap out experts* in explicit routing
  - Lasso
  - MLP
  - LSTM
  - Mixing architectures between experts
- *Other objectives*
  - Differential Sharpe ratio (online RL)
  - Drawdown
  - Sortino ratio (downside risk only)
