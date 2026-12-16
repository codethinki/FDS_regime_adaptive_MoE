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
    - "Big" architecture of Willi et al. (2024): *every expert is a full policy network*
    - Expert $pi_k$: signals $->$ long-only weights over TLT, DBC, VNQ, IXN + cash (BIL)
  ],
  [
    - The router only decides *how much each expert counts*
    - Same experts, same training for every router: *only the routing differs*
  ],
)

== Theory: explicit vs. implicit regimes

#ta.cards(columns: 3)[
  / Explicit, hard: A regime model labels each day; *all weight on expert $k$* in regime $k$. \ Expert $k$ only learns from regime-$k$ days, so it has to specialise. #ta.fill(explicit)
  / Explicit, soft: The same regime model, but its *filtered probabilities* $P(s_t | x_(1:t))$ are the weights. \ Uncertain days are mixed. #ta.fill(explicit)
  / Implicit: A neural *gate* $"softmax"(f(x_t))$, trained with the experts on returns. \ No regime labels; it has to find any structure itself. #ta.fill(implicit)
]

#v(0.6em)
#grid(
  columns: (1fr, 1fr),
  gutter: 1.2em,
  [
    *Regime models* (fit on the S&P 500, causal online)
    - *HMM*: Gaussian hidden Markov model on daily returns
    - *Jump model* (Shu, Yu & Mulvey 2024): clustering of drawdown and Sortino features with a penalty per switch, so regimes persist
  ],
  [
    *Questions*: 
    - Does *explicit* regime modelling route better than *implicit* routing learned from the data?
    

    Baselines: *one network* (no MoE), *uniform* weights, *1/N*.
  ],
)

== How we did it

#ta.flowchart(
  gap: 1.8em,
  ta.node("data", (0, 0), [Daily data \ 5 ETFs, S&P 500, VIX]),
  ta.node("sig", right, [Causal signals \ momentum, volatility, \ correlations, drawdown]),
  ta.node("det", right, [Regime models \ HMM / jump model], fill: explicit),
  ta.node("train", right, [Train experts + router \ jointly, 5 seeds], fill: kit-green30),
  ta.node("wf", right, [Walk-forward \ 2017--2024], fill: kit-yellow30),
  ta.edge("data", "sig", "det", "train", "wf"),
)

#v(0.4em)
#grid(
  columns: (1fr, 1fr),
  gutter: 1.4em,
  [
    *Training*
    - Objective: mean $-$ 5 $dot$ variance of daily returns *after 10 bps costs*
    - Monthly rebalancing; experts *start at 1/N* and learn deviations
    - One shared setting for all routers, picked on validation
  ],
  [
    *Evaluation without look-ahead*
    - Each year retrained on *all years before it*, then judged on that year
    - Test period from Sep 2024 stays locked
    - Tests check that no weight uses future prices
  ],
)

== Results

#grid(
  columns: (1.1fr, 1fr),
  gutter: 1.4em,
  [
    *Sharpe ratio, 2017 -- Aug 2024* \
    #text(size: 0.8em)[out of sample, after costs, training from 2008 \
      #box(fill: explicit, width: 0.8em, height: 0.8em) explicit regimes
      #h(0.6em) #box(fill: implicit, width: 0.8em, height: 0.8em) learned gate
      #h(0.6em) #box(fill: kit-green30, width: 0.8em, height: 0.8em) no routing]
    #ta.bars(item-height: 1.15em, gap: 0.35em)[
      / Jump model, hard: 0.76 #ta.fill(explicit)
      / Learned gate: 0.70 #ta.fill(implicit)
      / 1/N: 0.63 #ta.fill(luma(190))
      / HMM, soft: 0.61 #ta.fill(explicit)
      / One network: 0.58
      / Uniform: 0.55
      / HMM, hard: 0.52 #ta.fill(explicit)
    ]
  ],
  [
    - *Jump-model routing is best*, ahead of #box[1/N] (the HMM routers are not)
    - *But no router beats 1/N significantly*: jump model vs. 1/N wins in 71~% of bootstrap samples
    - MoE takes *more risk*: 14~% volatility vs. 10~% for #box[1/N]
    - *More history helps*: starting in 2013 instead of 2008, every router falls below 1/N
  ],
)


*Answer so far:* explicit regimes help only with a good regime model, and the edge over 1/N is within noise.
