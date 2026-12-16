# Columbia Trading Tournament 2026: poker bots

The three Python poker bots I ran at the Columbia Trading Tournament (December 5–6, 2026) against a field of
120 competitors.

- **3rd of 120** in DRW's Pokerbots case (Day 1), a prize-winning finish
- **Reached the final table** in Seven Research's Pokerbots case (Day 2)
- **2nd of 120** on the cumulative Pokerbots leaderboard, +9,422 big blinds over 1,774 hands

| File | Where it played | Result with this version |
|---|---|---|
| [`day1_bot.py`](day1_bot.py) | Day 1, round 3: No-Limit Hold'em | +5,235 bb over 433 hands |
| [`day2_bot.py`](day2_bot.py) | Day 2 main round, second half: five poker variants | +4,866 bb over 450 hands |
| [`final_table_bot.py`](final_table_bot.py) | Day 2 final table: five poker variants, one buy-in | −31 bb over 268 hands |

These are the files as uploaded. I also changed their settings live from the event dashboard during play, so the
defaults in the code are not the only settings behind these results. Samples this short carry a lot of luck.

## How they work

- **Preflop:** opening ranges by position, plus a "jam" mode that goes all-in with a chosen share of hands.
- **Postflop:** Monte Carlo equity, adjusted for how the bettor has been playing.
- **Opponent models:** each bot tracks how often every opponent enters pots, raises, folds and shoves.
- **Day 2:** adds Pot-Limit Omaha, Short Deck, Red River and Crazy Pineapple, with a time-limited Omaha equity
  routine and a rule that Short Deck never uses jam mode.
- **Final table:** adds a guard against turn and river raising wars without a near-unbeatable hand, and protects
  a lead earlier.

## Running them

The bots need the organizers' `pokerbots` package (Columbia Quant Group). It is their code, so it is not included
here. With their starter kit:

```bash
python local_match.py day2_bot.py bots/house/equity_bot.py bots/house/aggro_bot.py --variant dealers_choice
```

Built with Claude Code.
