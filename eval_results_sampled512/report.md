```
Pretrained vs fine-tuned | sampled: temperature=0.7, top_p=0.9, seed=123, max_new_tokens=512

metric                 |   pretrained |          sft |      delta
----------------------------------------------------------------
gen/stop_rate          |       0.1887 |       0.9717 |     0.7830
gen/hit_max_rate       |       0.8113 |       0.0283 |    -0.7830
gen/mean_new_tokens    |        440.2 |        204.1 |     -236.0
gen/median_new_tokens  |          512 |          208 |       -304
gen/mean_rep4          |       0.5836 |       0.0760 |    -0.5076
gen/looping_rate       |       0.6981 |       0.0283 |    -0.6698
gen/leak_im_start_rate |       0.0000 |       0.0000 |     0.0000
```

Notes: nll = mean negative log-likelihood per token (lower is better); delta = sft - pretrained.
The pretrained model never saw the chat format, so it is expected to do badly on the chat metrics; the informative comparisons are replay_val loss and the mc/* accuracies (forgetting) and the stop-token numbers.
