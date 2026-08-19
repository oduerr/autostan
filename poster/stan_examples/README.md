# Agent-written Stan, verbatim

These are unedited `model.stan` files as the agents produced them. They are the
evidence behind the poster's claim that failures are *visible*: the artifact is
readable Stan, not a black box.

## The defective / correct pair (`world_cup_2026`)

| file | what it is |
|---|---|
| `wc26_defective.stan` | scores well and is wrong. Its `log_lik` is not a normalized density, so the NLPD is spuriously low. The bug is three characters wide and sits in `generated quantities`. |
| `wc26_winner.stan` | the same task, done correctly. |

Diff them. The audit that catches the first one is a single question asked of
the model's own scoring function: does `sum_y exp(log_lik(y))` equal 1?

## Two full trajectories

`iter_003 / 008 / 017 / 020` and `qwen_iter_002 / 007 / 012 / 015` are ordered
snapshots of two runs, showing the arc the poster describes: wrong likelihood →
right likelihood → structure. Iteration numbers are the agent's own; the gaps
are iterations that did not change the story.

The full 8-iteration trajectory behind Figure 1 of the poster, with its fitted
outputs, is in `../figures/fig1_provenance/run/`.
