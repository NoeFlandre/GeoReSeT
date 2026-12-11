# 0004. Failed labels are repaired in their round, and say how they were reached

Status: Accepted (2026-12-09)

## Context

In release v3.0, 1,674,788 sentences have no LFM2.5 label (in `unlabelled`, nearly all `truncated`) and
4,652,060 have Gemma's `failed`. An audit of the stored outputs found two causes:

- LFM2.5's reasoning runs out of its 4,096 tokens on short sentences (median 89 characters), weighing yes against
  no; its last lines usually lean one way.
- Gemma answered `yes` or `no` without thinking. The parser required the end of a thinking block, so it read
  those answers as unclosed thinking. The benchmark scored Gemma without thinking, so these are its benchmarked
  answers.

## Decision

- Gemma's stored outputs are read again: an answer with no thinking block is `direct`.
- A reasoning cut at the budget is closed for the model (`</think>`, `<channel|>`), which then answers greedily
  in at most 8 tokens: `forced`. Greedy decoding makes the stored reasoning the one the model would write again,
  so LFM2.5's is reused, not regenerated.
- Texts a round never labelled are labelled with that round's settings; LFM2.5's few finished but unreadable
  answers are asked again with its model card's sampling.
- The repair writes into the existing rounds: same folders, a new `answer` column (`reasoned`, `direct`,
  `forced`), the repair's settings in `labels/rounds.json`. Readers who want only reasoned answers filter on it.
- Before the runs, the forced answers are scored on the benchmark's own cut items.

## Consequences

- Nearly every sentence gets a decision from both models; what still fails keeps `decision = failed` and its
  `failure`, in both rounds alike.
- `unlabelled` holds only the texts the splitter left whole.
- A forced answer had less reasoning than the budget allows; `answer` keeps that visible.

## Amendment: no forced answers (benchmark, December 2026)

The pre-registered check failed. Closing the cut reasoning of the benchmark's 618 cut LFM2.5 items and forcing
an answer scored a balanced accuracy of 0.44 (yes 0.28, no 0.60; 82 still unreadable), below chance and far
under the 0.70 bar. Forced answers are therefore not used, and the `forced` answer is gone:

- Gemma labels every text it has no decision for, its own failures and LFM2.5's, in the mode that scores best
  on the whole benchmark: as its round ran (thinking, sampled; `reasoned`) if that scores at least as well as
  greedy without thinking (balanced accuracy 0.78 in the benchmark's own run; `direct`) and rarely runs out of
  tokens, otherwise without thinking. Both modes are scored in one job before the run.
- LFM2.5's failed texts are labelled again with its model card's sampling only if that recovers the benchmark's
  cut items with a balanced accuracy of at least 0.70; otherwise they stay `failed` in its round.
- An output that runs out of tokens again stays `failed` (`truncated`).

### Results (December 2026)

- LFM2.5's sampled retry on its 618 cut items: balanced accuracy 0.54 (10% still cut off). Below 0.70, so its
  failed texts stay `failed` in its round.
- Gemma on all 25,500 items, with no item unanswered in either mode: 0.80 as its round ran (thinking, sampled;
  recall yes 0.93, no 0.67), 0.79 greedy without thinking (yes 0.70, no 0.89). Thinking scores at least as well
  and never ran out, so the repair runs Gemma as its round ran, and its answers are `reasoned`.
