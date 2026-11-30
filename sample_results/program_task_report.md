# GRPO on unit-test-graded program synthesis

5 seeds; 95% Student-t interval across seeds. Greedy answers on all 12 problems.

| policy | solve rate (all hidden tests pass) |
|---|---:|
| after format warm-up only | 0.15 [0.04, 0.26] |
| after GRPO | 0.63 [0.48, 0.79] |
| shortcut: always "x" | 0.25 |
| shortcut: best single fixed expression | 0.25 |

Per seed: 0.50, 0.75, 0.67, 0.75, 0.50; 5 of 5 seeds beat the best shortcut. Distinct answers per seed: 6, 7, 7, 7, 5.

- seed 0: x * 1, x * 3, x + 3, x + 3, x * 1, x * 0, 2, 2, x * 0, x * 1, x * 2, x + 3
- seed 1: x - 0, x + 1, x + 2, x + 3, x - 0, x - 1, x - 2, x - 3, x - 3, x - 0, x + 3, x - 1
- seed 2: x + 0, x + 1, x + 2, x + 3, x + 0, x - 1, 3, x - 3, x - 3, x + 0, x + 3, x + 2
- seed 3: x + 0, x + 1, x + 2, x + 3, x + 0, x - 1, x - 2, x - 3, x - 3, x + 0, x + 3, x + 2
- seed 4: x * 1, x * 3, x + 3, x + 3, x * 1, x * 3, 1, 1, x * 0, x * 1, x + 3, x * 3
