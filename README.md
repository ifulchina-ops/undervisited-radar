# Undervisited Radar — Breakout Forecaster

[![make.fun competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ifulchina-ops/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ifulchina-ops/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

`main.py` (Python 3.13, standard library only) reads a snapshot from
`/input/<id>.in` and writes a ranked list of at most 10 game ids to
`/output/<id>.out`: the games under 25,000 visits most likely to pass
100,000 visits within 30 days.

How it works:

- A ridge regression fitted on the kit's 12 public practice snapshots
  predicts each game's log next-30-days visits from its recent level,
  count-weighted growth slope, mechanistic growth projections with a
  staying-power decay (favorites share + session length), spike/fade
  indicators, launch age, and the platform drift measured on established
  games. A lognormal tail converts the prediction to a breakout probability.
- A seeded Monte Carlo picks the list length that maximizes expected points
  under the 0.2/0.4/0.6 scoring bars, sampling the week kind
  (empty/quiet/normal/viral) from its drift posterior and conditioning each
  sampled breakout set on that kind's breakout-count range — so a dead week
  produces an empty list instead of wasted picks.

Run locally: `INPUT_DIR=<dir> OUTPUT_DIR=<dir> python3 main.py`
(the grader's `/input` and `/output` are the defaults).

License: 0BSD.
