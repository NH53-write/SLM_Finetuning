```
Pretrained vs fine-tuned

metric                                                 |   pretrained |          sft |      delta
------------------------------------------------------------------------------------------------
loss/test/nll_all                                      |       1.8795 |       1.3055 |    -0.5740
loss/test/ppl_all                                      |       6.5503 |       3.6894 |    -2.8609
loss/test/nll_content (assistant text, no stop tokens) |       1.7981 |       1.3121 |    -0.4860
loss/test/ppl_content                                  |       6.0384 |       3.7141 |    -2.3243
loss/test/nll_im_end (stop token)                      |      18.7617 |       0.5427 |   -18.2190
loss/test/p_im_end (prob. of true stop token)          |       0.0000 |       0.7755 |     0.7755
loss/replay_val/nll_all                                |       2.5959 |       2.6149 |     0.0190
loss/replay_val/ppl_all                                |      13.4084 |      13.6652 |     0.2568
gen/stop_rate                                          |       0.0943 |       0.6604 |     0.5660
gen/hit_max_rate                                       |       0.9057 |       0.3396 |    -0.5660
gen/mean_new_tokens                                    |        241.7 |        179.5 |   -62.2170
gen/median_new_tokens                                  |          256 |          208 |        -48
gen/mean_rep4                                          |       0.6796 |       0.1606 |    -0.5190
gen/looping_rate                                       |       0.8208 |       0.1887 |    -0.6321
gen/leak_im_start_rate                                 |       0.0000 |       0.0000 |     0.0000
mc/hellaswag/acc                                       |       0.3353 |       0.3340 |    -0.0013
mc/hellaswag/acc_norm                                  |       0.3924 |       0.3971 |     0.0048
mc/hellaswag/n                                         |        10042 |        10042 |          0
mc/arc_easy/acc                                        |       0.6183 |       0.6048 |    -0.0135
mc/arc_easy/acc_norm                                   |       0.5387 |       0.5417 |     0.0029
mc/arc_easy/n                                          |         2376 |         2376 |          0
mc/arc_challenge/acc                                   |       0.2645 |       0.2662 |     0.0017
mc/arc_challenge/acc_norm                              |       0.2918 |       0.2824 |    -0.0094
mc/arc_challenge/n                                     |         1172 |         1172 |          0
```

Notes: nll = mean negative log-likelihood per token (lower is better); delta = sft - pretrained.
The pretrained model never saw the chat format, so it is expected to do badly on the chat metrics; the informative comparisons are replay_val loss and the mc/* accuracies (forgetting) and the stop-token numbers.
