# u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/hotlinebro/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-61b256/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/hotlinebro/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-61b256/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Vibration trend classification and onset estimation (make.fun bounty
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`, $20).
`main.py` (Python 3.13, stdlib only) reads one JSON line from
`$MAKEFUN_INPUT_DIR/<id>.in` and writes `{"label", "onset_time"}` to
`$MAKEFUN_OUTPUT_DIR/<id>.out`. It splits inactive floor readings from
active ones, applies the insufficient-data rules, and scans windowed
medians against an adaptive baseline to find the onset and classify the
shape as `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
or `insufficient_data`.
