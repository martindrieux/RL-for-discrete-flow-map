# Reinforcement learning for discrete flow maps: results

Words used below:

- **Solve rate**: % of puzzles (or questions) where the whole answer is right. All models are scored on puzzles never seen in training.
- **Call**: one evaluation of the network. A flow map answers in $K$ calls.
- **More pretraining**: continuing to train the starting model with the pretraining loss, on the same data as before. No reward.
- **Equal compute**: both sides spend the same number of forward passes of the network (one backward pass counts as two forward passes). One RL step costs 4 pretraining steps on Sudoku and 8 on Sudoku-Extreme, so 5,000 RL steps with 4 calls = 20,000 and 40,000 pretraining steps. An RL step with 1 call costs one Sudoku pretraining step, so 5,000 steps with 1 call = 5,000 pretraining steps (details in A.2).
- **Seed**: an independent run. "3 seeds" means 3 independent runs.

Every table says which model is compared with which, and with how many seeds.

---

## 1. The idea

A flow map turns noise $z$ into an answer $y = (y_1, \dots, y_L)$ in $K$ calls. All positions are updated together at every call.

**Problem.** The steps are deterministic, so RL has no probability to work with. Summing over $z$ to get the probability of an answer, $\pi(y \mid c) = \mathbb{E}_z[\pi(y \mid z, c)]$, is hard.

**Solution.** The last call ends with logits $\ell_i(z, c)$ for each position $i$. We sample each position from them:

$$y_i \sim \mathrm{softmax}(\ell_i(z, c) / T), \qquad \log \pi_\theta(y \mid z, c) = \sum_{i=1}^{L} \log \pi_{\theta,i}(y_i \mid z, c).$$

The only random choices are $z$ and this last sampling. The distribution of $z$ does not depend on $\theta$, so for

$$J(\theta) = \mathbb{E}_z \mathbb{E}_{y \sim \pi_\theta(\cdot \mid z, c)}[R(y)]$$

the gradient is exactly

$$\nabla J = \mathbb{E}\big[(R(y) - b)\, \nabla_\theta \log \pi_\theta(y \mid z, c)\big].$$

We never need $\pi(y \mid c)$. Here $R(y) = 1$ if the whole answer is right and $0$ otherwise, and $b$ is the average reward of the other answers to the same puzzle. The gradient goes through all $K$ calls. This is a standard identity applied to the flow map's last step (see A.7). One RL step is written out in A.9.

---

## 2. Main results

### 2.1 Why flow maps? (before any RL)

Sudoku, 100k pretraining steps, same data and sizes, one seed. Number of calls per answer in parentheses.

| | 7.5M parameters | 22M parameters |
|---|---|---|
| Transformer writing the cells in order, best of 8 beams (up to 81 calls in sequence, for each beam) | 58.8 | 64.3 |
| Transformer with one call, all cells at once (1) | 65.5 | 83.6 |
| Flow map (4) | 87.8 | 93.7 |
| Flow map (32) | **90.9** | **95.5** |

Flow maps win when all cells must agree with each other. They do not win everywhere: on the target-number task (2.5) the left-to-right transformer is better before RL (72.3 against 58.1 for the flow map with its best sampling setting).

### 2.2 RL beats more pretraining, at equal compute

Sudoku: 7.5M flow map, start = 50k pretraining steps. RL: 5,000 steps with 4 calls, 3 seeds from the same start. Scores use 32 calls.

| | All puzzles | Puzzles with 50 or more blanks |
|---|---|---|
| Start | 85.8 | 54.2 |
| More pretraining, equal compute (70k steps in total) | 89.4 | 63.6 |
| More pretraining, 2.5 times the compute (100k steps) | 90.9 | 68.4 |
| **RL** (mean of 3 seeds: 95.0, 94.6, 95.4) | **95.0** | **82.1** |

Sudoku-Extreme: 1,000 training puzzles, 3 pretrained models (one per seed). Solve rate on 1,000 test puzzles, 32 calls.

| | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| Start (pretrained 160k / 200k / 200k steps, chosen on validation) | 24.2 | 23.5 | 22.2 | 23.3 |
| More pretraining, equal compute | 24.2 | 22.8 | 21.1 | 22.7 |
| **RL, 5,000 steps** | 28.2 | 32.3 | 28.3 | **29.6** |

RL is better than the start and better than more pretraining in all 3 seeds. Published reference numbers on Sudoku-Extreme (A.3): 1.0 and 13.1 for flow models without extra components, 84.1 (TRM) and 99.5 (flow reasoning models). Our results are far below the two specialized methods.

### 2.3 RL works without solutions for hard puzzles

Pretrain only on easy puzzles (at most 44 blanks). Then train with RL on harder puzzles (45 or more blanks), where the reward only checks if the answer is right. No solution is used. 3 RL runs from one pretrained model.

| | All puzzles | Puzzles with 50 or more blanks |
|---|---|---|
| Start (easy puzzles only) | 73.4 | 21.7 |
| More pretraining on easy puzzles, 2.5 times the compute | 76.7 | 28.7 |
| **RL, no hard solutions** | **87.2** | **56.6** |
| For reference: pretrained on all puzzles, with solutions, equal compute | 89.4 | 63.6 |

### 2.4 The same RL on transformers of the same size

Sudoku, 7.5M parameters, all models pretrained 50k steps, RL with the same settings.

| | Start | After RL | Seeds |
|---|---|---|---|
| Flow map, 4 calls in training, 32 in testing | 85.8 | **95.0** | 3 |
| Flow map, 1 call in training and testing | 48.4 | **57.8** | 1 |
| Transformer with one call | 60.5 | 59.1 (61.3 at its best learning rate) | 3 (1) |
| Left-to-right transformer, best of 8 beams | 52.8 | 40.0 (44.9 at its best learning rate) | 1 |

**Read with care.** The transformers start much lower on hard puzzles (5% and 3% of puzzles with 50 or more blanks, against 54% for the flow map), so they see few right answers to learn from. The flow map also uses 4 calls in training and 32 in testing.

With one call on both sides the flow map is not better than the transformer. See 2.7.

### 2.5 When several answers are right

Reach a target number from 4 numbers, with $+, -, \times, \div$ and each number used once. 64 answers sampled per question, 1,000 unseen questions, mean of 2 RL seeds. The two models start from similar solve rates. Solve rate = chance that one sampled answer is right.

| | Solve rate, start → RL | Distinct right answers among 64 |
|---|---|---|
| Flow map, start at about 22% | 21.6 → 31.5 | 4.4 → 4.6 |
| Left-to-right transformer, start at about 19% | 19.0 → 32.5 | 4.6 → 1.6 |
| Flow map, start at about 49% | 48.7 → 57.7 | 9.5 → 9.9 |
| Left-to-right transformer, start at about 47% | 46.8 → 59.0 | 9.5 → 5.2 |

The transformer gains a bit more accuracy (+13 against +10, and +12 against +9 points), but loses most of its different right answers. The flow map keeps them. A small penalty $0.03 \cdot KL(p_\theta \Vert p_{start})$ lets the transformer keep 8.4 distinct answers at 58% accuracy, so the gap is a tendency, not a clear win. At the higher start, better sampling of the untrained flow map already gives 58.1%, so RL's accuracy gain there is not established.

### 2.6 Where RL does not help

| Situation | More pretraining or true answers | RL |
|---|---|---|
| 3-digit multiplication, early checkpoint (10k steps), training continued for the same number of steps | 78.0 (more pretraining, 1 call) | 55.7 (1 call) |
| same, 4 calls | 79.8 (more pretraining), 83.1 (training on the true answers) | 58.8 |
| 4-digit multiplication, 200k-step checkpoint | 28.7–29.6 (true answers) | 26.9–27.8 |

Answers are the most likely digit at each position. One seed each. RL here uses a reward per digit, which needs the true digits. The lesson: **while pretraining is still improving and solved examples are free, RL loses.**

### 2.7 RL with a single call, and what each part contributes

Sudoku, 7.5M flow map, start = 50k pretraining steps. All rows below "Start" begin from that same model. Solve rate on all puzzles, by number of calls used for scoring. RL with 1 call is one seed; RL with 4 calls is the mean of 3. Compute is counted in pretraining steps (A.2).

| | Extra compute | 1 call | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|
| Start | 0 | 48.4 | 75.2 | 82.6 | 84.9 | 85.5 | 85.8 | 86.0 |
| More pretraining | 5,000 | 51.7 | 76.8 | 85.1 | 87.4 | 88.1 | 88.2 | 88.1 |
| **RL with 1 call** | 5,000 | **57.8** | 76.7 | 82.4 | 84.3 | 85.0 | 85.9 | 86.2 |
| More pretraining | 20,000 | 53.6 | 77.3 | 85.1 | 88.0 | 89.1 | 89.4 | 89.8 |
| **RL with 4 calls** | 20,000 | 51.9 | 77.0 | **92.2** | **94.4** | **94.8** | **95.0** | **95.1** |

The first pretraining row uses the same puzzles (45 or more blanks) and learning rate (3e-5) as RL. The second is the 70k-step checkpoint of the original pretraining (all puzzles, learning rate 3e-4).

1. **RL beats equal-compute pretraining at the number of calls it was trained with.** With 1 call: 57.8 against 51.7 (+6.0). With 4 calls: 92.2 against 85.1 (+7.1). Against the start, the gains are +9.3 and +9.6.
2. **The gain from 4 calls carries over to more calls, the gain from 1 call does not.** RL with 4 calls is still ahead at 32 calls (95.0 against 89.4). RL with 1 call is level with equal-compute pretraining at 2 calls (76.7 against 76.8) and **behind it from 4 calls on** (82.4 against 85.1 at 4, 85.9 against 88.2 at 32).
3. **RL does not help with fewer calls than in training.** RL with 4 calls is below equal-compute pretraining at 1 call (51.9 against 53.6) and level at 2 (77.0 against 77.3).
4. **With one call, the flow map is not better than the plain transformer** (same network, one call, 50k steps): 48.4 against 60.5 before RL, and 57.8 against 59.1 after RL. RL narrows the gap but does not close it.
5. **The high solve rate comes mostly from using several calls.** Without any RL, going from 1 to 32 calls takes the start from 48.4 to 85.8.
6. **RL with 1 call improves early and then stops:** on 1,000 validation grids, 50.1 at the start, 59.5 after 500 of the 5,000 steps, and 59.5 at the end.

**Compute.** The compute of RL is counted as the code runs it (A.2). Without repeated calls it would be 16 times lower, so pretraining received more compute than RL needs in every row. This makes RL's advantages larger at equal needed compute. It cannot turn the last part of point 2 around: from 4 calls on, RL with 1 call is no better than the start itself (82.4 against 82.6 at 4 calls, 85.9 against 85.8 at 32).

**What this does not show.** Only 1 and 4 calls were tried in training, and RL with 1 call is one seed at one learning rate. We have no transformer trained for several calls, so the effect of flow-map training and of several calls is only partly separated. RL on a transformer that starts as strong as the flow map was not run.

---

## 3. What we can and cannot claim

**We can claim**

- RL also beats equal-compute pretraining with a single call, when scored with one call (Sudoku, one seed): 57.8 against 51.7, start 48.4 (2.7).
- RL from a 0/1 reward improves a discrete flow map more than equal-compute pretraining on two Sudoku benchmarks (Sudoku: 3 RL runs from one pretrained model; Sudoku-Extreme: 3 pretrained models).
- RL trained with 4 calls keeps its gain when scored with more calls (up to 64), but not with fewer (2.7, 4.1). RL trained with 1 call does not keep its gain when scored with more calls (2.7). RL works from a correctness check alone (2.3).
- It keeps the variety of right answers, at similar accuracy, where the same RL makes a left-to-right transformer lose it.

**We cannot claim**

- That RL beats specialized methods on Sudoku-Extreme.
- That the flow map is what makes RL work: the transformers start weaker and use fewer calls. The test is RL on a transformer that starts as strong as the flow map.
- That we are the first to do RL on this kind of model (see A.7).

**Limits**

- Settings were chosen while looking at validation and test scores. The final numbers are not from a fresh set.
- Pretraining scores use averaged weights, RL scores use the raw weights. The pretraining controls were not tuned: one learning rate each.
- The left-to-right and one-call transformers were not tuned as much as the flow map.

**Not done**

- **Comparison at equal starting strength** (RL on a 22M transformer with one call, 83.6 at the start).

---

## 4. Solve rate as a function of the number of calls

### 4.1 Sudoku-Extreme (test, mean of 3 seeds)

RL was trained with 4 calls. It gains from 4 calls on. At 1 call nothing changes, and at 2 calls RL is lower than the start. More calls than 32 change little.

<!-- CALLS_SDX -->

| | 1 call | 2 calls | 4 calls | 8 calls | 16 calls | 32 calls | 64 calls |
|---|---|---|---|---|---|---|---|
| Start | 2.5 | 6.6 | 16.0 | 20.4 | 22.8 | 23.3 | 23.6 |
| More pretraining, equal compute | 2.5 | 7.4 | 16.6 | 20.3 | 22.4 | 22.7 | 23.0 |
| **RL, 5,000 steps with 4 calls** | 2.5 | 4.6 | 22.4 | 27.8 | 29.1 | 29.6 | 30.0 |

### 4.2 Sudoku, 7.5M flow map

RL was trained with 4 calls (3 seeds) or with 1 call (1 seed, same start and settings). What the tables show:

- The main comparison, with equal compute, is in 2.7. These tables add the 100k-step pretraining and the hardest puzzles.
- For puzzles with 50 or more blanks, one call is not enough for any of these models (at most 2.5).
- On those puzzles and with 32 calls, RL with 1 call (53.5) is no better than the start (54.2), while the same compute of pretraining reaches 61.8. RL with 4 calls reaches 82.1.

<!-- CALLS_SUDOKU -->

All puzzles:

| | 1 call | 2 calls | 4 calls | 8 calls | 16 calls | 32 calls | 64 calls |
|---|---|---|---|---|---|---|---|
| Start (50k pretraining steps) | 48.4 | 75.2 | 82.6 | 84.9 | 85.5 | 85.8 | 86.0 |
| More pretraining, compute equal to RL with 1 call (55k) | 51.7 | 76.8 | 85.1 | 87.4 | 88.1 | 88.2 | 88.1 |
| More pretraining, compute equal to RL with 4 calls (70k) | 53.6 | 77.3 | 85.1 | 88.0 | 89.1 | 89.4 | 89.8 |
| More pretraining, 2.5 times the compute (100k) | 57.1 | 80.7 | 87.8 | 90.1 | 90.8 | 90.9 | 91.0 |
| RL with 4 calls, mean of 3 seeds | 51.9 | 77.0 | 92.2 | 94.4 | 94.8 | 95.0 | 95.1 |
| **RL with 1 call**, 1 seed | 57.8 | 76.7 | 82.4 | 84.3 | 85.0 | 85.9 | 86.2 |

Puzzles with 50 or more blanks:

| | 1 call | 2 calls | 4 calls | 8 calls | 16 calls | 32 calls | 64 calls |
|---|---|---|---|---|---|---|---|
| Start (50k pretraining steps) | 0.2 | 24.4 | 44.5 | 51.1 | 53.5 | 54.2 | 54.6 |
| More pretraining, compute equal to RL with 1 call (55k) | 0.4 | 27.1 | 50.3 | 58.2 | 61.0 | 61.8 | 61.4 |
| More pretraining, compute equal to RL with 4 calls (70k) | 1.0 | 29.1 | 50.9 | 59.6 | 62.3 | 63.6 | 65.0 |
| More pretraining, 2.5 times the compute (100k) | 2.5 | 38.0 | 57.5 | 65.0 | 67.9 | 68.4 | 68.8 |
| RL with 4 calls, mean of 3 seeds | 1.1 | 26.8 | 72.4 | 80.1 | 81.6 | 82.1 | 82.6 |
| **RL with 1 call**, 1 seed | 2.3 | 27.6 | 42.5 | 48.7 | 50.8 | 53.5 | 54.4 |

---

# Appendix

## A.1 Setup

| | Sudoku | Sudoku-Extreme |
|---|---|---|
| Training puzzles | 50,000 generated grids, each used with random symmetry and 22–51 given digits | 1,000 puzzles per seed, random symmetry |
| Unseen puzzles for scoring | 2,000 puzzles from 1,000 separate grids | 1,000 validation and 1,000 test puzzles |
| Model | width 256, 6 blocks, 7.5M parameters (22M: width 384, 8 blocks) | same 7.5M model |
| Pretraining | 100k steps, batch 256, learning rate 3e-4 | 200k steps, batch 128, learning rate 3e-4 |
| RL | 5,000 steps, learning rate 3e-5, 16 puzzles and 16 answers per step, $T = 1$, $K = 4$ calls, $z = 0$ | same, $T = 1$, start chosen on validation |

- The flow map's input is the puzzle and a noisy answer. Given digits are fixed.
- RL on Sudoku only uses training puzzles with 45 or more blanks.
- Scoring starts from $z = 0$ and samples each position at $T = 0.1$, which is almost the most likely digit (average of 2 samples). It is the same for all flow maps and the one-call transformer.
- Sudoku: the start is the 50k-step checkpoint of a 100k-step pretraining run, not chosen by score. Sudoku-Extreme: the start is the checkpoint with the best validation score. RL runs keep their last step, fixed in advance.
- A solve rate measured on 2,000 or 1,000 puzzles has a standard error of about 0.5 to 1.5 points.

## A.2 Compute accounting

Cost in forward passes of the network: one forward pass costs 1, and forward + backward costs 3.

- Pretraining step, batch $B$: $4B$. Half the batch is one evaluation with gradient ($3$ per example); the other half has one with gradient and two without ($5$ per example).
- RL step, $N$ answers, $K$ calls: sampling costs $NK$ and the gradient costs $3NK$, so $4NK$.
- Sudoku: $N = 256$, $K = 4$ gives 4,096 passes; a pretraining step with $B = 256$ costs 1,024. So 5,000 RL steps equal 20,000 pretraining steps.
- Sudoku-Extreme: $B = 128$ costs 512, so 5,000 RL steps equal 40,000 pretraining steps.
- **Repeated calls.** On Sudoku and Sudoku-Extreme, $z = 0$ and the network has no dropout, so the 16 answers to one puzzle use identical calls. Only the 16 distinct puzzles need them: $16 \cdot 4 \cdot 4 = 256$ passes per step instead of 4,096, which is 16 times fewer. We checked this by running the code: the 16 copies give the same logits (difference exactly 0), and the update from the distinct puzzles alone has the same gradient (relative difference 2e-6). The numbers above count the code as written, so pretraining received 16 times the compute that RL really needs. **The comparisons with more pretraining are therefore conservative for RL.** This does not apply to the target-number task, where each answer has its own random $z$.
- We continue pretraining for this many steps. On Sudoku this is the 70k-step checkpoint of the same pretraining run. On Sudoku-Extreme we keep the best of the 10k, 20k, 30k and 40k-step checkpoints on validation, which can only help pretraining.

## A.3 Published numbers on Sudoku-Extreme

From "Flow Reasoning Models", arXiv:2606.29150, Table 1 and Table 2 (their measurement):

| Method | Parameters | Test solve rate |
|---|---|---|
| Flow-map language model | 7M | 1.0 |
| Plain flow model | 7M | 13.1 |
| HRM | 27.3M | 64.1 |
| TRM | 17.6M | 84.1 |
| EqR | 5M | 98.7 |
| Flow reasoning model | 7M | 99.5 |
| **Ours, pretrained only** | 7.5M | 23.3 |
| **Ours, RL (3 seeds)** | 7.5M | **29.6** |

Their 13.1 is 13.1 ± 0.7 over 3 seeds, for a plain flow model without their additions. Our pretrained model scores 23.3. We have not checked why ours is higher, so we do not claim to beat it. The puzzle counts match (1,000 training, 1,000 validation, 1,000 test), but the test puzzles may not be the same ones.

## A.4 Larger runs (not a fair comparison)

RL on Sudoku-Extreme using 1,000,000 additional training puzzles **without solutions**, with the reward as the only information. One seed, 4 calls, 32 calls in scoring. Every row uses the settings listed.

| Run | Compute, in pretraining steps | Validation | Test |
|---|---|---|---|
| Start | | 21.8 | 24.2 |
| 16 answers for each of 16 puzzles, 15,000 steps | 120k | 27.6 | 29.6 |
| 16 answers for each of the 16 most informative puzzles of 64 drawn, 5,000 steps | 70k | 33.6 | 33.3 |
| Same, $L = -\mathrm{mean}(r \log \pi(y))$ (only right answers push), 15,000 steps | 210k | 32.0 | 35.2 |
| 512 puzzles, 2 answers each, same loss, 15,000 steps | 480k | 37.2 | 40.5 |
| Same, 45,000 steps | 1.4M | 42.5 | 44.8 |
| Same, 75,000 steps (best on validation) | 2.4M | **45.3** | **46.9** |
| Same, 90,000 steps | 2.9M | 44.9 | 46.8 |

- The pretraining start used 160k steps. The larger runs have no equal-compute pretraining control and use 1M extra puzzles, so they cannot be compared with 29.6 or with published numbers.
- Test scores level off around 44 to 47 from 45,000 steps on.
- At similar compute as run (140k to 160k pretraining steps), the 16-of-64 setting at 10,000 steps and the 512 × 2 setting at 5,000 steps give the same test score (35.7 and 34.9). Without repeated calls (A.2), one step of 16-of-64 needs $64 \cdot 4 + 16 \cdot 4 \cdot 3 = 448$ passes and one step of 512 × 2 needs $512 \cdot 4 \cdot 4 = 8{,}192$, about 18 times more. So it is not established that spreading the answers helps, and it may be much less efficient.
- The same loss with a learning rate of 1e-4 is worse: 28.7 / 29.6 at 15,000 steps.
- RL on puzzles from the 1M set without selecting the most informative ones is no better than RL on the 1,000 training puzzles (27.6 / 29.6 against 26.8 / 30.0 at 15,000 steps, one seed).
- The scores come from one seed, and we looked at test scores throughout, so the best one is optimistic.
- The 1M puzzles exclude the validation and training puzzles by row number. We did not check whether a rotated or relabeled copy of a test puzzle is among them.

## A.5 Rewards and penalties

| What was tried | Result |
|---|---|
| Reward = share of blank cells that break no rule (Sudoku-Extreme, seed 0, same start) | 13.0 at 5,000 steps, 7.4 at 15,000 steps; the all-or-nothing reward gives 28.2 (start 24.2). Giving partial credit raises the average reward but lowers the share of solved grids |
| Penalty $\beta \cdot KL(p_\theta \Vert p_{start})$ on the last step (target number, 2 seeds, scored during training) | solve rate 56.5 → 53.4 → 51.0 → 49.1 for $\beta = 0, 0.01, 0.03, 0.1$ |
| Sampling at every call instead of the last one (Sudoku-Extreme, seed 0, validation, 32 calls) | 25.2 and 24.8 (8 and 4 calls) against 25.7 |
| Sampling at every call (4-digit multiplication) | 26–28% either way |
| RL on pretrained models trained for too long (seed 0, 200k steps, start 16.3) | 18.4 after RL, against 28.2 from the 160k-step model |
| Training with the pretraining loss on the model's own right answers (Sudoku-Extreme, one seed) | 24.0 and 25.5 with sampling at every call; 19.5 with the last-call sampling, 64 puzzles × 16 answers, and 0 at learning rate 3e-4. Few settings were tried, so this is not a conclusion about the method |

## A.6 Robustness: learning rates and seeds

| Model (Sudoku, 7.5M, from 50k steps) | Learning rate | After RL | Start |
|---|---|---|---|
| Flow map (3 seeds) | 3e-5 | 95.0, 94.6, 95.4 | 85.8 |
| Transformer with one call, 3 seeds | 3e-5 | 59.6, 59.0, 58.6 | 60.5 |
| Same, one seed each | 1e-5 / 1e-4 / 3e-4 | 61.3 / 49.6 / 0.0 | 60.5 |
| Left-to-right transformer, best of 8 beams, one seed each | 3e-5 / 1e-5 / 3e-6 | 40.0 / 43.2 / 44.9 | 52.8 |
| Same, greedy | 3e-5 / 1e-5 / 3e-6 | 34.6 / 37.9 / 37.1 | 38.4 |
| Flow map 22M (seeds 1 and 2) | 3e-5 | 97.5, 98.0 | 95.5 |
| Same, more pretraining with the same number of steps | | 96.0 | 95.5 |

- 22M: one seed was cut before its final evaluation, so it has 2 seeds. Its pretraining control is not at equal compute.
- For the left-to-right transformer we did not try a learning rate above 3e-5.
- Sudoku-Extreme, training on puzzles whose 16 answers disagree (1.75 times the compute per step): test 30.3, 31.3, 30.7 (mean 30.8), against 29.6 for RL without that choice.

## A.7 Related work

RL on flow maps is not new. What we found by reading or searching the papers (details incomplete for some):

| Paper | What it does | Difference from ours |
|---|---|---|
| Flow-Map GRPO, arXiv:2607.00535 | RL on flow maps for images | continuous outputs, adds randomness at intermediate steps |
| MeanFlowAdvantage, arXiv:2609.37670 | RL on a one-step flow map, including DNA sequences | continuous coordinates, reward-weighted regression, no token probabilities |
| Distribution matching for continuous language models, arXiv:2609.40235 | samples tokens from a model given a noisy state, with an exact gradient and the same baseline $b$ | the reward is a learned distillation signal, not task success; not a flow map; one call |
| CFRL, arXiv:2610.19080 | RL with a correctness check on a continuous flow language model, on Sudoku and target-number tasks | not a flow map, works on learned embeddings, noise at every step |
| Noise-space alignment, arXiv:2610.21125 | trains the starting noise of a few-step text model | does not change the generator |

Our claim to be first is therefore not made. Our combination is RL from task rewards on flow maps over one-hot tokens, with the last step's token probabilities as the policy and the gradient through all $K$ calls; we know of no paper that does exactly this, but our search was limited.

## A.8 Numbers to use in the poster's empty boxes

| Box | Number |
|---|---|
| Sudoku-Extreme, before RL | 23.3 (3 seeds) |
| Sudoku-Extreme, after RL | 29.6 (3 seeds); equal-compute pretraining 22.7 |
| 1 call vs 4 calls (solve rate at the same number of calls as in training) | 1 call: 48.4 → 57.8, equal-compute pretraining 51.7 (1 seed). 4 calls: 82.6 → 92.2, equal-compute pretraining 85.1 (3 seeds) |
| Left-to-right transformer, learning rate | best of 8 beams 40.0 (3e-5), 43.2 (1e-5), 44.9 (3e-6); start 52.8 |
| Reward per correct cell | not run. The related reward (share of cells breaking no rule) is worse than the 0/1 reward: 13.0 against 28.2 |
| Extra pretraining in the Sudoku table | 88.2 is at the same number of steps. At equal compute it is **89.4** |

## A.9 One RL step with 4 calls, in detail (Sudoku)

Puzzle $c$, $L = 81$ cells, $K = 4$ calls, network $\theta$. Each step:

1. **Draw puzzles.** 16 training puzzles with 45 or more blanks, each with a random symmetry. Each puzzle is copied 16 times, so $N = 256$ answers.
2. **Run the 4 calls, without randomness.** Start at $x_0 = 0$. The times are $t_k = t(k/4)$, with $t_0 = 0$ and $t_4 = 1$ ($t(\cdot)$ is the change of time used in pretraining). For $k = 0, 1, 2$:

$$x_{k+1} = \frac{1 - t_{k+1}}{1 - t_k}\, x_k + \frac{t_{k+1} - t_k}{1 - t_k}\, \mathrm{softmax}\big(\ell_{t_k, t_{k+1}}(x_k, c)\big)$$

   The 4th call gives the logits $\ell = \ell_{t_3, 1}(x_3, c)$. The given digits are fixed at every call.

3. **Sample the answer, only here.** Each blank cell is drawn independently at temperature $T = 1$: $y_i \sim p_{\theta,i} = \mathrm{softmax}(\ell_i / T)$. The 16 copies of a puzzle differ only by this sampling.
4. **Score.** $r_g = 1$ if the whole grid is right and $0$ otherwise, and $A_g = r_g - \frac{1}{15} \sum_{j \neq g} r_j$ over the other 15 answers to the same puzzle. If all 16 are right, or all wrong, then $A_g = 0$ and that puzzle gives no gradient.
5. **Update.** Recompute the 4 calls with gradient and take one step of

$$\mathcal{L} = -\frac{1}{N L} \sum_{g} A_g \sum_{i} \log p_{\theta,i}(y_{g,i} \mid c)$$

   (the given cells contribute 0). The gradient flows through all 4 calls, because $x_1, x_2, x_3$ are differentiable functions of $\theta$.

| Setting | Value |
|---|---|
| Steps | 5,000 |
| Optimizer | AdamW, learning rate 3e-5, no weight decay, gradient norm clipped at 1 |
| Extra terms | none: no KL penalty, no entropy term, no pretraining loss, no weight averaging |
| Sudoku-Extreme | same, with its 1,000 training puzzles instead of the rule on blanks |
| Scoring | the same calls from $x_0 = 0$, with 1 to 64 calls, sampling at $T = 0.1$ |

**As a decision problem, this is a single step.** The state is $(c, z)$, the action is the whole answer $y$, and the reward is $R(y)$. The 4 calls are not decisions: they are inside the policy $\pi_\theta(y \mid z, c)$, and nothing is sampled or rewarded between them. The reward reaches the first 3 calls only through the gradient (backpropagation). The other choice, sampling at every call, makes it a 4-step problem with states $x_k$ and actions $\hat y_k$, where the same final reward is used for every step and no gradient passes between steps. We tried it, and it was no better (A.5).

**On Sudoku there is no noise.** With $x_0 = 0$, a puzzle always gives the same logits, and the only randomness is step 3. Given the puzzle, the cells are independent. The agreement between cells comes from the calls, not from the sampling.
