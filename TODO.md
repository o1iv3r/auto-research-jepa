# To do: does the gain carry over to CIFAR-100?

Plan from 1 January 2027, not started. It tests whether the recipe also works with 100 classes. It does not test harder images:
size and kind of the photos are the same as in CIFAR-10. STL-10 or Tiny ImageNet would be the step after that.

**Success, fixed in advance:** after 80 minutes the winner beats every baseline that was run by more than 2 points on the test images.

## Before the runs

- [ ] Look at the 80-minute run of the wide baseline on CIFAR-10 (`results/confirm-80min/`). If it is no better than the normal
      baseline, drop it here. That saves about $2.80.
- [ ] Write a loader and a probe for 100 classes in new files. `benchmark/` is fixed to 10 classes and stays as it is.
- [ ] Use the official split: 50,000 training and 10,000 test images, no validation set.
- [ ] Fix the training time in advance and score only the final model, once. No early stopping: without validation images the
      stopping point would be chosen on the test images.
- [ ] Keep all settings of winner and baselines as they are on CIFAR-10. No tuning.

## Runs on a Modal A10

| Runs | Number | Estimated cost |
|---|---|---|
| Winner, baseline, wide baseline (`WIDTH=128`): 80 minutes, 1 seed each | 3 | $4.60 |
| The same three: 20 minutes, 3 seeds each | 9 | $3.70 |
| The CIFAR-10 encoders in `results/confirm-80min/`, probed on CIFAR-100 | 2 | under $0.10 |
| **Total** | **14** | **about $8.50** |

- The 20-minute runs measure the noise between seeds, and the step to 80 minutes shows whether there is still improvement.
- The third row tests whether the features carry over, not only the recipe.
- They can run in parallel, which takes 1.5 to 2 hours. Every run stays far below $10.

## Afterwards

- [ ] Add the result to [`docs/experiments.html`](docs/experiments.html), question 9, with the number of seeds.
