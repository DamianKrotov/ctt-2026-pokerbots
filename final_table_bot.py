"""Columbia CTT poker bot, v4 (Day-2 base). Built on the Day-1 final bot.

What changed from Day 1 (data: 513 round-3 hands, 45 shown shove-calls, 33 shown shoves):
  * The field calls preflop shoves with a strong range (AA was 7 of 45 shown calls).
    So "jam" now shoves only hands that beat that calling range (top ~8%), ranked by
    equity against it (FIELD_EQ), and plays every other hand normally.
  * "auto" (default): measured jam until the stack reaches lock_bb big blinds (1000 =
    100k), then standard. Drops back to jam if the stack falls below it.
  * N14: tracks how often each opponent calls a 20+ bb raise; widens the jam range into
    folders and narrows it into callers.
  * Standard preflop uses position-based opening percentages instead of Chen points.
    Day-1 standard opened only 13% of unopened pots and folded 30 hands in a row.
  * "lockdown": protect a lead. Plays only AA/KK (all-in), folds everything else.
  * "pushfold": the Day-1 wide jam (top 15-40% by seat, fold the rest). Max variance.
  * Unknown shovers are modeled as the top shover_range_pct of hands by equity order
    (the field shoves AQ, AT, A9 often; Chen order missed those).

Postflop is the Day-1 logic: Monte Carlo equity, range-adjusted by the bettor's style,
N6 river weak-hand fold, N11 one-pair discipline. Stdlib only, single file, MyBot.
"""
from __future__ import annotations

import bisect
import random
import time

from pokerbots import Bot, Call, Check, Fold, Raise
from pokerbots.cards import fmt, full_deck, is_red, parse_many
from pokerbots.engine.variants import VARIANTS
from pokerbots.helpers import equity, hand_name, pot_odds

LIVE_PARAMETERS = {
    "mode": {"type": "choice",
             "label": "Play style: auto = jam until lock, then standard",
             "options": ["auto", "standard", "jam", "lockdown", "pushfold", "aggressive"],
             "default": "auto"},
    "lock_bb": {"type": "number", "label": "Auto: switch jam to standard at this stack (big blinds)",
                "min": 100, "max": 5000, "default": 300},
    "jam_pct": {"type": "number", "label": "Jam: open-shove the top X% of hands (BTN/SB x1.5)",
                "min": 0, "max": 40, "default": 8},
    "reshove_pct": {"type": "number", "label": "Jam: re-shove over one raise with the top X%",
                    "min": 0, "max": 25, "default": 5},
    "jam_rest": {"type": "boolean", "label": "Jam: play other hands normally (off = fold them)",
                 "default": True},
    "jam_cap_bb": {"type": "number", "label": "Max shove size in big blinds (0 = whole stack)",
                   "min": 0, "max": 2000, "default": 0},
    "open_scale": {"type": "number", "label": "Opening range size (1 = normal, 0.6 tight, 1.5 loose)",
                   "min": 0.3, "max": 2.0, "default": 1.0},
    "defend_scale": {"type": "number", "label": "Calling range vs raises (1 = normal)",
                     "min": 0.3, "max": 2.0, "default": 1.0},
    "call_margin": {"type": "number", "label": "Postflop: extra equity needed to call",
                    "min": -0.05, "max": 0.15, "default": 0.06},
    "aggression": {"type": "number", "label": "Bet size multiplier",
                   "min": 0.7, "max": 1.4, "default": 1.2},
    "bluff_freq": {"type": "number", "label": "Bluff frequency vs folders",
                   "min": 0.0, "max": 0.9, "default": 0.0},
    "anti_shove": {"type": "boolean", "label": "Call shoves by equity vs the shover's range",
                   "default": True},
    "shover_range_pct": {"type": "number", "label": "Assumed range of an unknown shover (top X%)",
                         "min": 3, "max": 100, "default": 20},
    "shove_margin": {"type": "number", "label": "Extra equity needed to call a shove",
                     "min": -0.10, "max": 0.15, "default": 0.02},
    "name_reads": {"type": "boolean", "label": "Players named like shovers (ShoveAllIn) shove any two",
                   "default": True},
    "randomize": {"type": "boolean", "label": "Per-process random style", "default": True},
}

# One switch that moves many knobs at once.
MODES = {
    "standard":   {"open": 1.00, "defend": 1.00, "agg": 1.00, "bluff": 0.00, "margin": 0.00,
                   "value": 0.00, "tight": 0.0, "three_bet": 0.0, "jam3": False},
    "aggressive": {"open": 1.25, "defend": 1.20, "agg": 1.15, "bluff": 0.00, "margin": -0.01,
                   "value": -0.03, "tight": -1.5, "three_bet": -0.5, "jam3": False},
    # Measured jam: shove the top jam_pct% (by equity vs the field's calling range),
    # re-shove the top reshove_pct% over one raise, play the rest like standard.
    "jam":        {"open": 1.00, "defend": 1.00, "agg": 1.00, "bluff": 0.00, "margin": 0.00,
                   "value": 0.00, "tight": 0.0, "three_bet": 0.0, "jam3": False, "jam": True},
    # Day-1 wide push/fold: shove top 15-40% by seat, fold the rest. Max variance.
    "pushfold":   {"open": 1.00, "defend": 1.00, "agg": 1.00, "bluff": 0.00, "margin": -0.04,
                   "value": 0.04, "tight": 0.0, "three_bet": 0.0, "jam3": False, "jam": True,
                   "pushfold": True},
    # Protect a lead: AA/KK all-in, fold the rest, never bet postflop without a monster.
    "lockdown":   {"open": 0.0, "defend": 0.0, "agg": 1.00, "bluff": 0.00, "margin": 0.10,
                   "value": 0.10, "tight": 3.0, "three_bet": 9.0, "jam3": False, "lockdown": True},
}

# v4 opening ranges (share of all hands, equity order) by seats left to act; 0 = button.
OPEN_PCT = {0: 0.40, 1: 0.26, 2: 0.19, 3: 0.15, 4: 0.13, 5: 0.12}
SB_OPEN = 0.36

RANKS = "23456789TJQKA"
HOLDEM_LIKE = ("nlhe", "red_river", "short_deck")


def _eff_street(state):
    """Red River: a red first river card means another card (river2) is coming,
    so play the first river like a turn; river2 is the real river."""
    st = state.street
    try:
        if st == "river2":
            return "river"
        if st == "river" and state.variant == "red_river" and len(state.board) >= 5 \
                and str(state.board[4])[-1] in "hd":
            return "turn"
    except Exception:
        pass
    return st


# N8: the Day-1 field has a pure shove bot ("ShoveAllIn", round-2 leader). Tables reshuffle
# every 2-3 hands, so we rarely see it shove twice. Read its name instead.
SHOVER_WORDS = ("shove", "allin", "jam", "pushbot")


def _looks_like_shover(name) -> bool:
    n = "".join(ch for ch in str(name or "").lower() if ch.isalnum())
    return any(w in n for w in SHOVER_WORDS)


def _mode_name(state) -> str:
    """Resolve "auto": measured jam while the stack is under lock_bb big blinds."""
    name = _param(state, "mode")
    if name == "auto":
        try:
            total = state.my_stack + state.my_player.bet
            name = "jam" if total < _param(state, "lock_bb") * state.big_blind else "standard"
        except Exception:
            name = "standard"
    # D2-SDSAFE: Short Deck hands run close and the field calls shoves; never jam there.
    try:
        if state.variant == "short_deck" and name in ("jam", "pushfold"):
            name = "standard"
    except Exception:
        pass
    return name if name in MODES else "standard"


def _mode(state) -> dict:
    return MODES[_mode_name(state)]


def _param(state, key):
    params = getattr(state, "_data", {}).get("parameters") or {}
    return params.get(key, LIVE_PARAMETERS[key]["default"])


def chen(hole) -> float:
    """Chen formula: fast, well-known preflop strength score for 2 cards."""
    r1, r2 = sorted((RANKS.index(hole[0][0]), RANKS.index(hole[1][0])), reverse=True)
    top = {12: 10, 11: 8, 10: 7, 9: 6}.get(r1, (r1 + 2) / 2)
    if r1 == r2:
        return max(5.0, top * 2)
    s = top
    if hole[0][1] == hole[1][1]:
        s += 2
    gap = r1 - r2 - 1
    s -= {0: 0, 1: 1, 2: 2, 3: 4}.get(gap, 5)
    if gap <= 1 and r1 < 10:
        s += 1
    return s


# Chen score for every 2-card combo, so we can sample "top X%" ranges fast.
_DECK = full_deck(False)
CHEN_INT = {(a, b): chen([fmt(a), fmt(b)]) for i, a in enumerate(_DECK) for b in _DECK[i + 1:]}
CHEN_SORTED = sorted(CHEN_INT.values(), reverse=True)


def chen_cut(frac: float) -> float:
    idx = max(0, min(len(CHEN_SORTED) - 1, int(frac * len(CHEN_SORTED)) - 1))
    return CHEN_SORTED[idx]


# N12: heads-up all-in equity vs one random hand for the 169 starting hands (engine
# evaluator, 1,500 deals each). Shove ranges use this, not Chen: Chen overrates suited
# connectors, and against callers what matters is all-in equity.
PF_EQ = {"22": 0.494, "32o": 0.315, "32s": 0.36, "33": 0.543, "42o": 0.32, "42s": 0.361, "43o": 0.355, "43s": 0.412, "44": 0.569, "52o": 0.345, "52s": 0.39, "53o": 0.361, "53s": 0.419, "54o": 0.382, "54s": 0.417, "55": 0.607, "62o": 0.355, "62s": 0.367, "63o": 0.36, "63s": 0.395, "64o": 0.383, "64s": 0.395, "65o": 0.388, "65s": 0.398, "66": 0.622, "72o": 0.336, "72s": 0.398, "73o": 0.365, "73s": 0.406, "74o": 0.376, "74s": 0.415, "75o": 0.402, "75s": 0.456, "76o": 0.436, "76s": 0.459, "77": 0.673, "82o": 0.371, "82s": 0.405, "83o": 0.35, "83s": 0.393, "84o": 0.402, "84s": 0.417, "85o": 0.412, "85s": 0.447, "86o": 0.429, "86s": 0.471, "87o": 0.456, "87s": 0.494, "88": 0.703, "92o": 0.402, "92s": 0.432, "93o": 0.384, "93s": 0.435, "94o": 0.408, "94s": 0.423, "95o": 0.43, "95s": 0.447, "96o": 0.451, "96s": 0.499, "97o": 0.469, "97s": 0.49, "98o": 0.499, "98s": 0.509, "99": 0.712, "A2o": 0.542, "A2s": 0.559, "A3o": 0.56, "A3s": 0.582, "A4o": 0.597, "A4s": 0.596, "A5o": 0.578, "A5s": 0.622, "A6o": 0.593, "A6s": 0.607, "A7o": 0.597, "A7s": 0.61, "A8o": 0.601, "A8s": 0.614, "A9o": 0.59, "A9s": 0.616, "AA": 0.856, "AJo": 0.635, "AJs": 0.675, "AKo": 0.654, "AKs": 0.681, "AQo": 0.654, "AQs": 0.685, "ATo": 0.601, "ATs": 0.633, "J2o": 0.459, "J2s": 0.476, "J3o": 0.474, "J3s": 0.46, "J4o": 0.478, "J4s": 0.521, "J5o": 0.466, "J5s": 0.495, "J6o": 0.467, "J6s": 0.512, "J7o": 0.484, "J7s": 0.522, "J8o": 0.51, "J8s": 0.552, "J9o": 0.513, "J9s": 0.54, "JJ": 0.782, "JTo": 0.534, "JTs": 0.573, "K2o": 0.491, "K2s": 0.524, "K3o": 0.492, "K3s": 0.527, "K4o": 0.517, "K4s": 0.547, "K5o": 0.534, "K5s": 0.556, "K6o": 0.54, "K6s": 0.545, "K7o": 0.557, "K7s": 0.589, "K8o": 0.569, "K8s": 0.597, "K9o": 0.566, "K9s": 0.584, "KJo": 0.617, "KJs": 0.629, "KK": 0.834, "KQo": 0.6, "KQs": 0.625, "KTo": 0.598, "KTs": 0.62, "Q2o": 0.503, "Q2s": 0.494, "Q3o": 0.481, "Q3s": 0.502, "Q4o": 0.478, "Q4s": 0.514, "Q5o": 0.513, "Q5s": 0.5, "Q6o": 0.489, "Q6s": 0.52, "Q7o": 0.526, "Q7s": 0.518, "Q8o": 0.523, "Q8s": 0.567, "Q9o": 0.572, "Q9s": 0.57, "QJo": 0.593, "QJs": 0.596, "QQ": 0.805, "QTo": 0.57, "QTs": 0.593, "T2o": 0.435, "T2s": 0.443, "T3o": 0.422, "T3s": 0.457, "T4o": 0.422, "T4s": 0.467, "T5o": 0.447, "T5s": 0.5, "T6o": 0.465, "T6s": 0.503, "T7o": 0.459, "T7s": 0.48, "T8o": 0.513, "T8s": 0.529, "T9o": 0.509, "T9s": 0.539, "TT": 0.749}


# v4: all-in equity vs the Day-1 field's shove-calling range (45 shown calls: AA x7, KK x2,
# QQ, JJ x3, TT x2, 66, AK, AQ x3, AT, A9 x3, A8 x2, A5, A2, KQ, KJ x2, K8 x2, K7, K6,
# QJ x2, QT, J9, T8, 92s, 65s, 53o, 52o x2). Jam, re-shove and lockdown rank hands by this.
FIELD_EQ = {"22": 0.376, "32o": 0.265, "32s": 0.296, "33": 0.389, "42o": 0.261, "42s": 0.301, "43o": 0.284, "43s": 0.351, "44": 0.434, "52o": 0.22, "52s": 0.348, "53o": 0.276, "53s": 0.354, "54o": 0.285, "54s": 0.344, "55": 0.433, "62o": 0.265, "62s": 0.284, "63o": 0.268, "63s": 0.346, "64o": 0.306, "64s": 0.336, "65o": 0.326, "65s": 0.359, "66": 0.444, "72o": 0.288, "72s": 0.28, "73o": 0.269, "73s": 0.337, "74o": 0.303, "74s": 0.373, "75o": 0.311, "75s": 0.344, "76o": 0.324, "76s": 0.358, "77": 0.466, "82o": 0.264, "82s": 0.311, "83o": 0.277, "83s": 0.296, "84o": 0.256, "84s": 0.301, "85o": 0.287, "85s": 0.346, "86o": 0.303, "86s": 0.356, "87o": 0.331, "87s": 0.351, "88": 0.489, "92o": 0.287, "92s": 0.324, "93o": 0.263, "93s": 0.319, "94o": 0.293, "94s": 0.314, "95o": 0.294, "95s": 0.368, "96o": 0.309, "96s": 0.342, "97o": 0.321, "97s": 0.363, "98o": 0.347, "98s": 0.371, "99": 0.489, "A2o": 0.409, "A2s": 0.429, "A3o": 0.423, "A3s": 0.429, "A4o": 0.421, "A4s": 0.44, "A5o": 0.425, "A5s": 0.439, "A6o": 0.393, "A6s": 0.434, "A7o": 0.428, "A7s": 0.478, "A8o": 0.434, "A8s": 0.459, "A9o": 0.433, "A9s": 0.493, "AA": 0.865, "AJo": 0.506, "AJs": 0.526, "AKo": 0.547, "AKs": 0.549, "AQo": 0.519, "AQs": 0.569, "ATo": 0.491, "ATs": 0.496, "J2o": 0.298, "J2s": 0.323, "J3o": 0.291, "J3s": 0.342, "J4o": 0.304, "J4s": 0.318, "J5o": 0.29, "J5s": 0.334, "J6o": 0.314, "J6s": 0.326, "J7o": 0.333, "J7s": 0.376, "J8o": 0.34, "J8s": 0.331, "J9o": 0.332, "J9s": 0.386, "JJ": 0.621, "JTo": 0.366, "JTs": 0.391, "K2o": 0.359, "K2s": 0.386, "K3o": 0.362, "K3s": 0.374, "K4o": 0.345, "K4s": 0.384, "K5o": 0.307, "K5s": 0.364, "K6o": 0.336, "K6s": 0.39, "K7o": 0.388, "K7s": 0.403, "K8o": 0.394, "K8s": 0.39, "K9o": 0.35, "K9s": 0.414, "KJo": 0.401, "KJs": 0.479, "KK": 0.681, "KQo": 0.455, "KQs": 0.467, "KTo": 0.392, "KTs": 0.428, "Q2o": 0.312, "Q2s": 0.321, "Q3o": 0.284, "Q3s": 0.395, "Q4o": 0.324, "Q4s": 0.369, "Q5o": 0.307, "Q5s": 0.371, "Q6o": 0.348, "Q6s": 0.364, "Q7o": 0.341, "Q7s": 0.356, "Q8o": 0.334, "Q8s": 0.37, "Q9o": 0.346, "Q9s": 0.391, "QJo": 0.394, "QJs": 0.413, "QQ": 0.611, "QTo": 0.364, "QTs": 0.426, "T2o": 0.301, "T2s": 0.326, "T3o": 0.306, "T3s": 0.341, "T4o": 0.304, "T4s": 0.314, "T5o": 0.283, "T5s": 0.345, "T6o": 0.3, "T6s": 0.337, "T7o": 0.34, "T7s": 0.353, "T8o": 0.347, "T8s": 0.354, "T9o": 0.357, "T9s": 0.391, "TT": 0.553}


def _pf_key(hole) -> str:
    r = sorted((hole[0][0], hole[1][0]), key=RANKS.index, reverse=True)
    if r[0] == r[1]:
        return r[0] + r[1]
    return r[0] + r[1] + ("s" if hole[0][1] == hole[1][1] else "o")


def _build_top_frac() -> dict:
    out, cum = {}, 0
    for k in sorted(PF_EQ, key=lambda k: -PF_EQ[k]):
        cum += 6 if len(k) == 2 else (4 if k[2] == "s" else 12)
        out[k] = cum / 1326
    return out


TOP_FRAC = _build_top_frac()


def _build_field_frac() -> dict:
    out, cum = {}, 0
    for k in sorted(FIELD_EQ, key=lambda k: -FIELD_EQ[k]):
        cum += 6 if len(k) == 2 else (4 if k[2] == "s" else 12)
        out[k] = cum / 1326
    return out


FIELD_FRAC = _build_field_frac()


def _field_frac(hole) -> float:
    """Share of hands at least as good as this one for an all-in vs field callers."""
    try:
        return FIELD_FRAC[_pf_key(hole)]
    except Exception:
        return 1.0


# Top-fraction (equity order) for every 2-card combo, for range sampling.
TF_INT = {(a, b): TOP_FRAC.get(_pf_key([fmt(a), fmt(b)]), 1.0)
          for i, a in enumerate(_DECK) for b in _DECK[i + 1:]}


def _top_frac(hole) -> float:
    """Share of all starting hands at least as strong as this one (0.01 = top 1%)."""
    try:
        return TOP_FRAC[_pf_key(hole)]
    except Exception:
        return 1.0


# D2-PORT: per-variant preflop tables (tools/build_field_eq.py, 3,000 deals per class).
# The Day-1 engine ranks hands by all-in equity vs one random hand (open/call ranges) and vs
# the Day-1 field's shove-calling range (jam/re-shove/call-a-shove). Short deck uses its own
# deck and evaluator (fractions over 630 combos); red river deals river2 on a red fifth card.
# Crazy pineapple plays as Hold'em after the discard: a 3-card hand is ranked by its best
# 2-card subset, mapped to its share of all 3-card hands (Q[i] = best-subset fraction at
# share (i+1)/200).
VAR_PF_EQ = {"short_deck":{"66":0.387,"76s":0.381,"76o":0.352,"77":0.444,"86s":0.41,"86o":0.373,"87s":0.421,"87o":0.407,"88":0.501,"96s":0.427,"96o":0.4,"97s":0.475,"97o":0.435,"98s":0.5,"98o":0.48,"99":0.566,"T6s":0.431,"T6o":0.406,"T7s":0.466,"T7o":0.436,"T8s":0.513,"T8o":0.473,"T9s":0.521,"T9o":0.502,"TT":0.625,"J6s":0.409,"J6o":0.392,"J7s":0.453,"J7o":0.414,"J8s":0.491,"J8o":0.485,"J9s":0.54,"J9o":0.501,"JTs":0.577,"JTo":0.543,"JJ":0.637,"Q6s":0.46,"Q6o":0.422,"Q7s":0.448,"Q7o":0.447,"Q8s":0.493,"Q8o":0.475,"Q9s":0.52,"Q9o":0.498,"QTs":0.574,"QTo":0.564,"QJs":0.563,"QJo":0.541,"QQ":0.646,"K6s":0.451,"K6o":0.445,"K7s":0.488,"K7o":0.463,"K8s":0.492,"K8o":0.471,"K9s":0.527,"K9o":0.509,"KTs":0.584,"KTo":0.556,"KJs":0.586,"KJo":0.572,"KQs":0.604,"KQo":0.582,"KK":0.691,"A6s":0.503,"A6o":0.472,"A7s":0.53,"A7o":0.512,"A8s":0.553,"A8o":0.524,"A9s":0.557,"A9o":0.542,"ATs":0.582,"ATo":0.551,"AJs":0.594,"AJo":0.565,"AQs":0.594,"AQo":0.583,"AKs":0.595,"AKo":0.591,"AA":0.751},"red_river":{"22":0.469,"32s":0.381,"32o":0.332,"33":0.497,"42s":0.38,"42o":0.36,"43s":0.407,"43o":0.364,"44":0.533,"52s":0.386,"52o":0.347,"53s":0.433,"53o":0.377,"54s":0.446,"54o":0.399,"55":0.578,"62s":0.385,"62o":0.345,"63s":0.41,"63o":0.379,"64s":0.419,"64o":0.393,"65s":0.441,"65o":0.425,"66":0.595,"72s":0.396,"72o":0.338,"73s":0.418,"73o":0.373,"74s":0.438,"74o":0.388,"75s":0.457,"75o":0.403,"76s":0.458,"76o":0.452,"77":0.647,"82s":0.418,"82o":0.375,"83s":0.43,"83o":0.362,"84s":0.421,"84o":0.41,"85s":0.452,"85o":0.409,"86s":0.488,"86o":0.452,"87s":0.481,"87o":0.47,"88":0.682,"92s":0.443,"92o":0.4,"93s":0.456,"93o":0.397,"94s":0.441,"94o":0.42,"95s":0.48,"95o":0.444,"96s":0.472,"96o":0.46,"97s":0.497,"97o":0.477,"98s":0.515,"98o":0.482,"99":0.695,"T2s":0.456,"T2o":0.418,"T3s":0.462,"T3o":0.419,"T4s":0.487,"T4o":0.434,"T5s":0.488,"T5o":0.444,"T6s":0.506,"T6o":0.466,"T7s":0.512,"T7o":0.475,"T8s":0.527,"T8o":0.499,"T9s":0.552,"T9o":0.524,"TT":0.714,"J2s":0.493,"J2o":0.439,"J3s":0.472,"J3o":0.45,"J4s":0.486,"J4o":0.456,"J5s":0.498,"J5o":0.479,"J6s":0.503,"J6o":0.48,"J7s":0.519,"J7o":0.488,"J8s":0.551,"J8o":0.501,"J9s":0.558,"J9o":0.53,"JTs":0.594,"JTo":0.55,"JJ":0.744,"Q2s":0.488,"Q2o":0.458,"Q3s":0.518,"Q3o":0.483,"Q4s":0.517,"Q4o":0.484,"Q5s":0.522,"Q5o":0.507,"Q6s":0.539,"Q6o":0.523,"Q7s":0.538,"Q7o":0.506,"Q8s":0.551,"Q8o":0.538,"Q9s":0.585,"Q9o":0.561,"QTs":0.613,"QTo":0.57,"QJs":0.601,"QJo":0.555,"QQ":0.764,"K2s":0.53,"K2o":0.483,"K3s":0.531,"K3o":0.502,"K4s":0.549,"K4o":0.518,"K5s":0.55,"K5o":0.531,"K6s":0.573,"K6o":0.532,"K7s":0.568,"K7o":0.558,"K8s":0.581,"K8o":0.562,"K9s":0.59,"K9o":0.555,"KTs":0.615,"KTo":0.571,"KJs":0.625,"KJo":0.615,"KQs":0.62,"KQo":0.607,"KK":0.788,"A2s":0.579,"A2o":0.533,"A3s":0.583,"A3o":0.554,"A4s":0.571,"A4o":0.563,"A5s":0.589,"A5o":0.561,"A6s":0.583,"A6o":0.58,"A7s":0.597,"A7o":0.59,"A8s":0.592,"A8o":0.592,"A9s":0.614,"A9o":0.584,"ATs":0.632,"ATo":0.634,"AJs":0.661,"AJo":0.63,"AQs":0.648,"AQo":0.632,"AKs":0.659,"AKo":0.649,"AA":0.831}}
VAR_FIELD_EQ = {"short_deck":{"66":0.345,"76s":0.36,"76o":0.333,"77":0.407,"86s":0.354,"86o":0.338,"87s":0.41,"87o":0.38,"88":0.429,"96s":0.386,"96o":0.346,"97s":0.422,"97o":0.391,"98s":0.427,"98o":0.424,"99":0.45,"T6s":0.394,"T6o":0.364,"T7s":0.415,"T7o":0.392,"T8s":0.448,"T8o":0.428,"T9s":0.457,"T9o":0.453,"TT":0.494,"J6s":0.372,"J6o":0.338,"J7s":0.4,"J7o":0.376,"J8s":0.424,"J8o":0.396,"J9s":0.443,"J9o":0.441,"JTs":0.49,"JTo":0.488,"JJ":0.536,"Q6s":0.366,"Q6o":0.359,"Q7s":0.381,"Q7o":0.369,"Q8s":0.413,"Q8o":0.387,"Q9s":0.463,"Q9o":0.41,"QTs":0.481,"QTo":0.448,"QJs":0.48,"QJo":0.464,"QQ":0.571,"K6s":0.381,"K6o":0.382,"K7s":0.403,"K7o":0.395,"K8s":0.439,"K8o":0.373,"K9s":0.445,"K9o":0.421,"KTs":0.48,"KTo":0.448,"KJs":0.493,"KJo":0.469,"KQs":0.494,"KQo":0.466,"KK":0.598,"A6s":0.452,"A6o":0.403,"A7s":0.438,"A7o":0.443,"A8s":0.475,"A8o":0.47,"A9s":0.498,"A9o":0.474,"ATs":0.509,"ATo":0.49,"AJs":0.537,"AJo":0.539,"AQs":0.536,"AQo":0.531,"AKs":0.544,"AKo":0.549,"AA":0.725},"red_river":{"22":0.383,"32s":0.324,"32o":0.285,"33":0.392,"42s":0.319,"42o":0.28,"43s":0.351,"43o":0.299,"44":0.409,"52s":0.33,"52o":0.295,"53s":0.346,"53o":0.295,"54s":0.374,"54o":0.323,"55":0.419,"62s":0.32,"62o":0.283,"63s":0.341,"63o":0.297,"64s":0.374,"64o":0.32,"65s":0.38,"65o":0.344,"66":0.441,"72s":0.328,"72o":0.252,"73s":0.355,"73o":0.29,"74s":0.36,"74o":0.319,"75s":0.376,"75o":0.335,"76s":0.404,"76o":0.361,"77":0.474,"82s":0.319,"82o":0.285,"83s":0.323,"83o":0.279,"84s":0.342,"84o":0.287,"85s":0.35,"85o":0.321,"86s":0.377,"86o":0.334,"87s":0.394,"87o":0.342,"88":0.461,"92s":0.328,"92o":0.293,"93s":0.344,"93o":0.292,"94s":0.349,"94o":0.295,"95s":0.356,"95o":0.317,"96s":0.359,"96o":0.328,"97s":0.375,"97o":0.339,"98s":0.384,"98o":0.345,"99":0.489,"T2s":0.345,"T2o":0.312,"T3s":0.358,"T3o":0.308,"T4s":0.344,"T4o":0.305,"T5s":0.353,"T5o":0.304,"T6s":0.382,"T6o":0.342,"T7s":0.377,"T7o":0.335,"T8s":0.385,"T8o":0.369,"T9s":0.398,"T9o":0.357,"TT":0.517,"J2s":0.352,"J2o":0.309,"J3s":0.359,"J3o":0.313,"J4s":0.351,"J4o":0.32,"J5s":0.363,"J5o":0.332,"J6s":0.351,"J6o":0.329,"J7s":0.388,"J7o":0.338,"J8s":0.387,"J8o":0.338,"J9s":0.391,"J9o":0.352,"JTs":0.426,"JTo":0.37,"JJ":0.563,"Q2s":0.361,"Q2o":0.326,"Q3s":0.36,"Q3o":0.321,"Q4s":0.366,"Q4o":0.332,"Q5s":0.383,"Q5o":0.33,"Q6s":0.37,"Q6o":0.335,"Q7s":0.368,"Q7o":0.325,"Q8s":0.384,"Q8o":0.35,"Q9s":0.406,"Q9o":0.362,"QTs":0.431,"QTo":0.372,"QJs":0.441,"QJo":0.402,"QQ":0.608,"K2s":0.387,"K2o":0.355,"K3s":0.372,"K3o":0.348,"K4s":0.391,"K4o":0.356,"K5s":0.395,"K5o":0.344,"K6s":0.407,"K6o":0.379,"K7s":0.404,"K7o":0.37,"K8s":0.402,"K8o":0.382,"K9s":0.415,"K9o":0.381,"KTs":0.45,"KTo":0.418,"KJs":0.475,"KJo":0.438,"KQs":0.488,"KQo":0.444,"KK":0.67,"A2s":0.462,"A2o":0.407,"A3s":0.455,"A3o":0.409,"A4s":0.456,"A4o":0.425,"A5s":0.461,"A5o":0.425,"A6s":0.454,"A6o":0.425,"A7s":0.47,"A7o":0.429,"A8s":0.466,"A8o":0.44,"A9s":0.482,"A9o":0.448,"ATs":0.507,"ATo":0.486,"AJs":0.522,"AJo":0.492,"AQs":0.538,"AQo":0.531,"AKs":0.578,"AKo":0.544,"AA":0.812}}
CP_FIELD_Q = [0.0045,0.0045,0.009,0.009,0.009,0.0136,0.0136,0.0181,0.0181,0.0181,0.0211,0.0211,0.0256,0.0256,0.0287,0.0287,0.0377,0.0377,0.0377,0.0377,0.0377,0.0407,0.0498,0.0498,0.0498,0.0498,0.0588,0.0588,0.0588,0.0588,0.0618,0.0649,0.0649,0.0739,0.0739,0.0739,0.0784,0.0784,0.0784,0.083,0.083,0.086,0.089,0.089,0.092,0.0965,0.0965,0.0965,0.0995,0.1086,0.1086,0.1086,0.1086,0.1131,0.1131,0.1161,0.1192,0.1237,0.1237,0.1237,0.1267,0.1357,0.1357,0.1403,0.1403,0.1403,0.1493,0.1493,0.1523,0.1644,0.1644,0.1674,0.1704,0.1795,0.1795,0.1885,0.2006,0.2006,0.2036,0.2157,0.2247,0.2247,0.2247,0.2247,0.2278,0.2368,0.2368,0.2368,0.2459,0.2459,0.2459,0.2459,0.264,0.264,0.264,0.267,0.27,0.273,0.273,0.276,0.2836,0.2836,0.2836,0.2926,0.2926,0.2956,0.2986,0.3017,0.3062,0.3062,0.3092,0.3122,0.3152,0.3183,0.3213,0.3243,0.3273,0.3303,0.3394,0.3394,0.3394,0.3454,0.3544,0.3544,0.3544,0.3575,0.3665,0.3665,0.3695,0.3786,0.3786,0.3816,0.3906,0.3906,0.3906,0.3937,0.3997,0.3997,0.4057,0.4087,0.4118,0.4118,0.4238,0.4238,0.4329,0.4329,0.4419,0.4419,0.4419,0.451,0.451,0.454,0.457,0.4661,0.4751,0.4781,0.4811,0.4842,0.4902,0.4992,0.4992,0.5113,0.5113,0.5204,0.5204,0.5234,0.5294,0.5415,0.5505,0.5596,0.5596,0.5686,0.5686,0.5777,0.5807,0.5897,0.5897,0.5958,0.6048,0.6169,0.6199,0.629,0.635,0.641,0.6531,0.6712,0.6742,0.7014,0.7104,0.7195,0.7376,0.7466,0.7587,0.7707,0.7919,0.8039,0.8401,0.8582,0.9005,0.9638]
CP_TOP_Q = [0.0045,0.0045,0.009,0.009,0.009,0.0136,0.0136,0.0181,0.0181,0.0181,0.0226,0.0226,0.0226,0.0271,0.0271,0.0317,0.0317,0.0317,0.0347,0.0347,0.0377,0.0407,0.0407,0.0452,0.0452,0.0543,0.0543,0.0543,0.0543,0.0543,0.0633,0.0633,0.0633,0.0633,0.0724,0.0724,0.0724,0.0724,0.0754,0.0784,0.0784,0.0814,0.086,0.086,0.086,0.089,0.092,0.092,0.1011,0.1011,0.1011,0.1041,0.1041,0.1071,0.1101,0.1146,0.1146,0.1176,0.1267,0.1267,0.1267,0.1357,0.1357,0.1357,0.1448,0.1448,0.1448,0.1538,0.1538,0.1538,0.1538,0.1629,0.1629,0.1719,0.1719,0.175,0.178,0.181,0.19,0.19,0.1991,0.1991,0.1991,0.2021,0.2021,0.2112,0.2142,0.2172,0.2293,0.2323,0.2413,0.2413,0.2413,0.2443,0.2443,0.2534,0.2534,0.2534,0.2579,0.2579,0.267,0.267,0.267,0.27,0.279,0.279,0.2881,0.3002,0.3002,0.3062,0.3062,0.3122,0.3167,0.3167,0.3288,0.3379,0.3379,0.3409,0.3499,0.3499,0.3499,0.359,0.362,0.365,0.3741,0.3741,0.3861,0.3861,0.3861,0.3891,0.3952,0.3982,0.4103,0.4193,0.4193,0.4193,0.4284,0.4374,0.4374,0.4374,0.4404,0.4495,0.4495,0.4525,0.4615,0.4615,0.4615,0.4706,0.4736,0.4796,0.4827,0.4947,0.4947,0.4947,0.5023,0.5023,0.5053,0.5083,0.5294,0.5475,0.5475,0.5596,0.5686,0.5686,0.5897,0.5928,0.6018,0.6018,0.6139,0.6229,0.632,0.638,0.6561,0.6561,0.6621,0.6712,0.6802,0.6802,0.6833,0.6953,0.7074,0.7074,0.7104,0.7315,0.7315,0.7406,0.7526,0.7677,0.7738,0.7858,0.7858,0.8009,0.819,0.8311,0.8401,0.8552,0.8733,0.8914,0.9155,0.9457]


def _build_frac(eq: dict, total: int) -> dict:
    out, cum = {}, 0
    for k in sorted(eq, key=lambda k: -eq[k]):
        cum += 6 if len(k) == 2 else (4 if k[2] == "s" else 12)
        out[k] = cum / total
    return out


VAR_TOP_FRAC = {v: _build_frac(t, 630 if v == "short_deck" else 1326) for v, t in VAR_PF_EQ.items()}
VAR_FIELD_FRAC = {v: _build_frac(t, 630 if v == "short_deck" else 1326)
                  for v, t in VAR_FIELD_EQ.items()}


def _tf_int(variant: str, deck) -> dict:
    tf = VAR_TOP_FRAC[variant]
    return {(a, b): tf.get(_pf_key([fmt(a), fmt(b)]), 1.0)
            for i, a in enumerate(deck) for b in deck[i + 1:]}


VAR_TF_INT = {"short_deck": _tf_int("short_deck", full_deck(True)),
              "red_river": _tf_int("red_river", _DECK)}


def _cp_share(best: float, q) -> float:
    """Share of 3-card hands whose best 2-card subset is at least as good as `best`."""
    return max(0.005, bisect.bisect_right(q, best + 1e-9) / 200.0)


def _cp_inv(share: float, q) -> float:
    """Best-subset fraction at a given share of 3-card hands."""
    return q[max(0, min(199, int(share * 200) - 1))]


def _fracs(variant: str, hole) -> tuple:
    """(open-order, jam-order) share of hands at least as good as `hole` in this variant."""
    try:
        if variant in VAR_TOP_FRAC and len(hole) == 2:
            k = _pf_key(hole)
            return VAR_TOP_FRAC[variant].get(k, 1.0), VAR_FIELD_FRAC[variant].get(k, 1.0)
        if variant == "crazy_pineapple" and len(hole) == 3:
            subs = ([hole[0], hole[1]], [hole[0], hole[2]], [hole[1], hole[2]])
            bt = min(_top_frac(s) for s in subs)
            bf = min(_field_frac(s) for s in subs)
            return _cp_share(bt, CP_TOP_Q), _cp_share(bf, CP_FIELD_Q)
    except Exception:
        pass
    return _top_frac(hole), _field_frac(hole)


def _has_pair(hole, ranks="AK") -> bool:
    rs = [c[0] for c in hole]
    return any(rs.count(r) >= 2 for r in ranks)


class Opp:
    """Running stats with priors, so a few hands don't swing the model."""
    __slots__ = ("hands", "vpip", "pfr", "aggr", "pas", "faced", "folds", "jams", "bigf", "bigc")

    def __init__(self):
        self.hands, self.vpip, self.pfr = 6.0, 1.5, 0.9      # prior: 25% / 15%
        self.aggr, self.pas = 2.0, 2.0                       # prior AF = 1
        self.faced, self.folds = 4.0, 1.6                    # prior fold-to-bet 40%
        self.jams = 0.1                                      # preflop raises to 20+ BB
        # v4: response to a 20+ bb preflop raise. Day 1: 7 of 21 of our shoves went
        # unanswered with ~3.5 players behind, so about 27% call per player.
        self.bigf, self.bigc = 3.0, 0.8

    @property
    def vpip_r(self): return self.vpip / self.hands
    @property
    def pfr_r(self): return self.pfr / self.hands
    @property
    def af(self): return self.aggr / max(0.5, self.pas)
    @property
    def ftb(self): return self.folds / self.faced
    @property
    def jam_r(self): return self.jams / self.hands
    @property
    def callbig_r(self): return self.bigc / self.bigf


class MyBot(Bot):
    def __init__(self):
        self.rng = random.Random(random.SystemRandom().getrandbits(64))
        self.opps: dict[str, Opp] = {}
        self.ms_per_iter = 0.05
        self.me_id = None
        self.bb = 100
        self.hand_ct = 0
        self.broken: dict[str, int] = {}   # N7: team_id -> last hand with a timeout/auto action
        self._roll_style()

    # ------------------------------------------------------------- style
    def _roll_style(self):
        r = self.rng
        self.style = {
            "tight": r.uniform(-0.6, 0.6),      # Chen-point shift
            "open": r.uniform(2.3, 3.1),        # open size in BB
            "value": r.uniform(0.55, 0.80),     # value bet, pot fraction
            "station_value": r.uniform(0.80, 1.10),
            "bluff": r.uniform(0.80, 1.20),     # multiplier on bluff_freq
            "cbet": r.uniform(0.33, 0.55),
            "trap": r.uniform(0.05, 0.15),      # slow-play monsters sometimes
            "margin": r.uniform(-0.01, 0.02),
            "scale": r.uniform(0.88, 1.12),     # v4: range size multiplier
        }
        self.flat = {"tight": 0.0, "open": 2.7, "value": 0.66, "station_value": 0.95,
                     "bluff": 1.0, "cbet": 0.45, "trap": 0.08, "margin": 0.0, "scale": 1.0}

    def S(self, state, key):
        return self.style[key] if _param(state, "randomize") else self.flat[key]

    def opp(self, tid) -> Opp:
        o = self.opps.get(tid)
        if o is None:
            o = self.opps[tid] = Opp()
        return o

    # ----------------------------------------------------------- learning
    def on_round_start(self, info):
        self.me_id = getattr(info, "_data", {}).get("team_id")
        self.bb = getattr(info, "_data", {}).get("big_blind", 100) or 100

    # ------------------------------------------- prediction-market telemetry
    # Logs one "[MKT]" line per hand to the bot log on the team page. Read-only:
    # it never changes a decision. See MARKET_STRATEGY.md for how to use it.
    def on_hand_start(self, state):
        self._mkt_t0 = time.monotonic()

    def _market_log(self, result):
        try:
            c = sorted((p["committed"] for p in result.players if p["committed"]), reverse=True)
            pot = sum(c) - (c[0] - c[1]) if len(c) > 1 else 0          # contested pot
            yes = pot >= 20 * self.bb
            dec = sum(1 for a in result.history if a["action"] not in ("small_blind", "big_blind"))
            t0 = getattr(self, "_mkt_t0", None)
            secs = time.monotonic() - t0 if t0 else 0.0
            if secs < 1.0:                     # local matches have no pacing
                secs = 12.5 * dec
            m = getattr(self, "_mkt", None) or [0, 0, 0.0, 0.0]        # n, yes, w, w_yes
            m[0] += 1; m[1] += yes; m[2] += secs + 3; m[3] += (secs + 3) * yes
            self._mkt = m
            print(f"[MKT] pot={pot / self.bb:.0f}bb {'YES' if yes else 'no '} dec={dec} "
                  f"secs={secs:.0f} | hands={m[0]} raw={m[1] / m[0]:.2f} "
                  f"weighted={m[3] / m[2]:.2f}")
        except Exception:
            pass

    def on_hand_end(self, result):
        self._market_log(result)
        self.hand_ct += 1
        try:
            for a in result.history:
                if a.get("source") not in (None, "bot", "coerced", "invalid"):
                    self.broken[a["team_id"]] = self.hand_ct
        except Exception:
            pass
        try:
            seen_vpip, seen_pfr, seen_jam = set(), set(), set()
            street_bet = {}
            big_seen, big_by, answered = False, None, set()
            for p in result.players:
                self.opp(p["team_id"]).hands += 1
            for a in result.history:
                tid, act, st = a["team_id"], a["action"], a["street"]
                o = self.opp(tid)
                if st == "preflop":
                    if big_seen and tid != big_by and tid not in answered \
                            and act in ("call", "raise", "fold"):
                        answered.add(tid)
                        o.bigf += 1
                        if act != "fold":
                            o.bigc += 1
                    if act == "raise" and (a.get("amount") or 0) >= 20 * self.bb and not big_seen:
                        big_seen, big_by = True, tid
                    if act in ("call", "raise") and tid not in seen_vpip:
                        seen_vpip.add(tid); o.vpip += 1
                    if act == "raise" and tid not in seen_pfr:
                        seen_pfr.add(tid); o.pfr += 1
                    if act == "raise" and (a.get("amount") or 0) >= 20 * self.bb \
                            and tid not in seen_jam:
                        seen_jam.add(tid); o.jams += 1
                    continue
                facing = street_bet.get(st, False)
                if act == "raise":
                    o.aggr += 1
                    street_bet[st] = True
                elif act == "call":
                    o.pas += 1
                if facing and act in ("fold", "call", "raise"):
                    o.faced += 1
                    if act == "fold":
                        o.folds += 1
        except Exception:
            pass

    # ------------------------------------------------------------ helpers
    def _raise_to(self, state, frac):
        frac *= _param(state, "aggression") * _mode(state)["agg"] * self.rng.uniform(0.88, 1.12)
        target = state.current_bet + int(frac * (state.pot + state.to_call))
        target = max(state.min_raise_to, min(target, state.max_raise_to))
        # Commit fully instead of leaving a tiny stack behind.
        me = state.my_player
        if state.max_raise_to - target < 0.3 * (state.pot + target):
            target = state.max_raise_to
        return Raise(int(target)) if state.can_raise and me.stack > 0 else None

    def _equity(self, state, n_opp):
        var = state.variant
        if var == "plo":
            return self._equity_plo(state, n_opp)
        budget_ms = 220.0
        heavy = 10.0 if var == "plo" else (1.5 if var == "crazy_pineapple" else 1.0)
        iters = int(budget_ms / max(0.01, self.ms_per_iter * heavy * n_opp))
        iters = max(60, min(iters, 600))
        t0 = time.perf_counter()
        eq = equity(state.hole, state.board, n_opp, var, iterations=iters, rng=self.rng)
        dt = (time.perf_counter() - t0) * 1000
        per = dt / (iters * heavy * n_opp)
        self.ms_per_iter = 0.7 * self.ms_per_iter + 0.3 * per
        return eq

    def _equity_plo(self, state, n_opp, budget_ms=120.0, max_iters=320):
        """D2-PLO: PLO equity in small chunks under a hard time budget."""
        t0 = time.perf_counter()
        end = t0 + budget_ms / 1000.0
        tot = 0.0
        done = 0
        chunk = 12
        while done < max_iters:
            tot += equity(state.hole, state.board, n_opp, "plo", iterations=chunk,
                          rng=self.rng) * chunk
            done += chunk
            now = time.perf_counter()
            per = (now - t0) / done
            if now + per * chunk > end:
                break
        return tot / done if done else 0.5

    def _plo_pre_score(self, hole):
        """D2-PLO: cheap PLO hand score on a Chen-like scale (~0-20)."""
        rv = {r: i for i, r in enumerate("23456789TJQKA", 2)}
        ranks = sorted((rv[c[0]] for c in hole), reverse=True)
        suits = [c[1] for c in hole]
        cnt = {}
        for r in ranks:
            cnt[r] = cnt.get(r, 0) + 1
        sc = 0.0
        # pairs
        for r, k in cnt.items():
            if k == 2:
                sc += 3.0 + (r - 2) * 0.55          # AA ~ 9.6, KK ~ 9.0, 22 ~ 3
            elif k >= 3:
                sc += (r - 2) * 0.25 - 1.0          # trips are bad
        # suitedness
        sc_cnt = {}
        for c in hole:
            sc_cnt.setdefault(c[1], []).append(rv[c[0]])
        nsuited = 0
        for su, rs in sc_cnt.items():
            if len(rs) >= 2:
                nsuited += 1
                hi = max(rs)
                sc += 1.5 + (2.0 if hi == 14 else (1.0 if hi >= 12 else 0.3))
            if len(rs) >= 3:
                sc -= 1.5                            # three-flush wastes a card
        # connectedness among distinct ranks
        uniq = sorted(set(ranks), reverse=True)
        for a in range(len(uniq)):
            for b in range(a + 1, len(uniq)):
                gap = uniq[a] - uniq[b]
                if gap == 1:
                    sc += 1.2
                elif gap == 2:
                    sc += 0.7
                elif gap == 3:
                    sc += 0.3
        # high cards
        sc += sum(max(0, r - 9) for r in ranks) * 0.35
        # dangler: lowest card far from the rest and not paired / suited with others
        lo = ranks[-1]
        if cnt[lo] == 1 and ranks[-2] - lo >= 4:
            lo_suit = [c[1] for c in hole if rv[c[0]] == lo][0]
            if suits.count(lo_suit) == 1:
                sc -= 1.5
        if cnt.get(14) == 2 and nsuited:
            sc += 2.0                                # suited aces premium
        return sc

    def _range_equity(self, state, frac, budget_s=0.25):
        """Equity heads-up vs a "top frac of hands" range (all-in equity order, v4)."""
        var = VARIANTS[state.variant]
        hole, board = parse_many(state.hole), parse_many(state.board)
        known = set(hole) | set(board)
        deck = [c for c in full_deck(var.short_deck) if c not in known]
        need = max(0, 5 - len(board))
        # D2-PORT: variant open-order table; a crazy pineapple range of 3-card hands is a
        # tighter range of kept 2-card hands; red river deals river2 on a red fifth card.
        tfi = VAR_TF_INT.get(state.variant, TF_INT)
        if state.variant == "crazy_pineapple":
            frac = _cp_inv(min(1.0, frac), CP_TOP_Q)
        cp3 = len(hole) == 3
        rr = var.red_river
        won = n = 0.0
        tries = 0
        end = time.perf_counter() + budget_s
        while n < 800 and tries < 40000:
            tries += 1
            if (tries & 63) == 0 and time.perf_counter() > end:
                break
            draw = self.rng.sample(deck, need + 3)
            a, b = draw[0], draw[1]
            if tfi.get((a, b) if a < b else (b, a), 1.0) > frac:
                continue
            full = board + draw[2:2 + need]
            if rr and len(full) == 5 and is_red(full[4]):
                full = full + [draw[2 + need]]
            h = hole
            if cp3:
                flop = full[:3]
                h = max(([hole[0], hole[1]], [hole[0], hole[2]], [hole[1], hole[2]]),
                        key=lambda k: var.evaluate(k, flop))
            mine, theirs = var.evaluate(h, full), var.evaluate([a, b], full)
            n += 1
            won += 1.0 if mine > theirs else (0.5 if mine == theirs else 0.0)
        return won / n if n else 0.5

    def _last_aggressor(self, state, street=None):
        for a in reversed(state.history):
            if a["action"] == "raise" and (street is None or a["street"] == street):
                return a["team_id"]
        return None

    # ------------------------------------------------------------- action
    def _is_broken(self, state, tid) -> bool:
        if self.broken.get(tid, -99) >= self.hand_ct - 1:      # this or the last hand
            return True
        return any(a.get("team_id") == tid and a.get("source") not in (None, "bot", "coerced",
                   "invalid") for a in state.history)

    def _steal_broken(self, state):
        """N7: a seat that times out or is down checks or folds automatically.
        When every opponent left in the hand is such a seat, the cheapest raise wins."""
        opps = state.active_opponents
        if not opps or any(p.all_in for p in opps):
            return None
        if not all(self._is_broken(state, p.team_id) for p in opps):
            return None
        if state.can_raise:
            return Raise(int(state.min_raise_to))
        return Check() if state.can_check else None

    def get_action(self, state):
        try:
            act = self._steal_broken(state)
            if act is not None:
                return act
            if state.street == "preflop":
                act = self._preflop(state)
            else:
                act = self._postflop(state)
        except Exception as e:  # never time out or crash on a bug
            print("error:", repr(e))
            act = None
        if act is None:
            return Check() if state.can_check else Fold()
        return act

    # ----------------------------------------------------------- preflop
    def _pre_score(self, state):
        if state.variant in HOLDEM_LIKE:
            s = chen(state.hole)
            if state.variant == "short_deck":
                s -= 1.0  # stronger average hands in a short deck
            return s
        if state.variant == "plo":
            return self._plo_pre_score(state.hole)
        # Omaha / Pineapple: map equity vs 1 random hand onto the Chen scale.
        eq = self._equity(state, 1)
        return (eq - 0.5) * 40 + 7

    # ------------------------------------------------------------ v4 preflop
    def _shove(self, state):
        """All-in, or raise to jam_cap_bb big blinds when the cap is set."""
        if not state.can_raise:
            return Call()
        cap = _param(state, "jam_cap_bb") or 0
        target = state.max_raise_to
        if cap > 0:
            target = max(state.min_raise_to, min(state.max_raise_to, int(cap * state.big_blind)))
        return Raise(int(target))

    def _preflop(self, state):
        if state.variant not in HOLDEM_LIKE + ("crazy_pineapple",):   # D2-PORT
            return self._preflop_score(state)
        return self._preflop_v4(state)

    def _preflop_v4(self, state):
        bb = state.big_blind
        mname = _mode_name(state)
        m = MODES[mname]
        tf, ff = _fracs(state.variant, state.hole)       # D2-PORT: per-variant tables
        n = len(state.players)
        pos = state.position
        after = (n - pos) % n if pos != 0 else 0          # seats left to act, 0 = button
        live = [p for p in state.players if p.stack > 0 or p.all_in]
        raises = [a for a in state.history if a["street"] == "preflop" and a["action"] == "raise"]
        limpers = sum(1 for a in state.history if a["street"] == "preflop" and a["action"] == "call")
        cb_bb = state.current_bet / bb
        my_total = state.my_stack + state.my_player.bet
        frac_stack = state.to_call / max(1, state.my_stack)
        facing_shove = bool(raises) and (cb_bb >= 20 or frac_stack > 0.4)
        fold = Check() if state.can_check else Fold()
        me_id = state.players[state.me].team_id
        i_raised = any(a["team_id"] == me_id for a in raises)

        if m.get("lockdown"):
            if _has_pair(state.hole):                      # AA, KK (D2-PORT: any deck)
                return self._shove(state)
            return fold

        if facing_shove:
            return self._vs_shove(state, raises, ff)

        raiser = self.opp(raises[-1]["team_id"]) if raises else Opp()
        loose = raiser.pfr_r > 0.30
        nit = raiser.pfr_r < 0.08 and raiser.hands > 30
        rmult = 1.3 if loose else (0.7 if nit else 1.0)

        # Jam modes: shove first in, or re-shove over one (non-shove) raise.
        if m.get("jam") and state.can_raise:
            if m.get("pushfold"):
                if not raises and pos != 2:
                    jp = 0.40 if pos == 1 else {0: 0.40, 1: 0.30, 2: 0.22}.get(after, 0.15)
                    return self._shove(state) if tf <= jp else fold
                if len(raises) == 1 and not i_raised:
                    return self._shove(state) if tf <= (0.20 if loose else 0.15) else fold
            else:
                if not raises and pos != 2:
                    jp = _param(state, "jam_pct") / 100.0 * (1.5 if pos in (0, 1) else 1.0)
                    jp *= self._fold_factor(state)
                    if ff <= jp:
                        return self._shove(state)
                elif len(raises) == 1 and not i_raised:
                    rp = _param(state, "reshove_pct") / 100.0 * rmult
                    if ff <= rp:
                        return self._shove(state)
                if not _param(state, "jam_rest"):
                    return fold

        scale = self.S(state, "scale")
        open_scale = _param(state, "open_scale") * m["open"] * scale
        defend_scale = _param(state, "defend_scale") * m["defend"] * scale
        if len(live) <= 3:
            open_scale *= 1.3

        if not raises:
            if pos == 2:                                   # big blind, unraised
                if limpers and state.can_raise and tf <= 0.06 * open_scale:
                    size = (3 + limpers) * bb
                    return Raise(int(max(state.min_raise_to, min(size, state.max_raise_to))))
                return fold
            pct = SB_OPEN if pos == 1 else OPEN_PCT.get(after, 0.12)
            pct *= open_scale * (0.7 if limpers else 1.0)
            if tf <= pct and state.can_raise:
                size = (self.S(state, "open") + limpers) * bb * self.rng.uniform(0.95, 1.08)
                return Raise(int(max(state.min_raise_to, min(size, state.max_raise_to))))
            if pos == 1 and state.to_call <= bb // 2 and tf <= pct * 1.3:
                return Call()                              # complete the small blind
            return fold

        if i_raised or len(raises) >= 2:                   # facing a 3-bet or more
            if ff <= 0.03 * rmult:
                return self._shove(state)
            if tf <= 0.07 * rmult * defend_scale and frac_stack < 0.30:
                return Call()
            return fold

        # Facing one raise. Bigger raises get narrower ranges.
        size_f = 1.0 if cb_bb <= 3.5 else (0.75 if cb_bb <= 6 else 0.55)
        callers_in = sum(1 for a in state.history if a["street"] == "preflop"
                         and a["action"] == "call" and a["team_id"] != me_id)
        three = 0.035 * rmult * size_f
        if pos == 2:
            call = 0.17
        elif after <= 1 and pos not in (1, 2):              # button / cutoff: in position
            call = 0.13
        else:
            call = 0.09
        call *= rmult * defend_scale * size_f * (0.8 if callers_in else 1.0)
        if tf <= three and state.can_raise and mname != "lockdown":
            size = state.current_bet * self.rng.uniform(2.8, 3.4) + callers_in * state.current_bet
            return Raise(int(max(state.min_raise_to, min(size, state.max_raise_to))))
        if tf <= max(call, three) and state.to_call <= 0.12 * my_total:
            return Call()
        return fold

    def _fold_factor(self, state) -> float:
        """Widen the jam range when the players left to act fold to big raises, narrow it
        when they call. 1.0 at the Day-1 average (27% call per player)."""
        try:
            left = [p for p in state.active_opponents if not p.all_in]
            if not left:
                return 1.0
            p_fold = base = 1.0
            for p in left:
                p_fold *= 1.0 - self.opp(p.team_id).callbig_r
                base *= 0.73
            return max(0.6, min(2.0, (p_fold / base) ** 0.5))
        except Exception:
            return 1.0

    def _vs_shove(self, state, raises, ff):
        """Someone raised 20+ bb or 40%+ of our stack. Call by equity vs their range."""
        bb = state.big_blind
        shover_id = raises[-1]["team_id"]
        if not _param(state, "anti_shove"):
            return Call() if ff <= 0.03 else Fold()
        others_in = [p for p in state.active_opponents if p.team_id != shover_id
                     and p.bet > bb and p.bet >= state.current_bet * 0.5]
        if others_in:                                      # shove already called: premiums only
            return Call() if ff <= 0.018 else Fold()
        behind = [p for p in state.active_opponents if p.team_id != shover_id
                  and not p.all_in and p.bet < state.current_bet]
        sh = self.opp(shover_id)
        seen = max(0.0, sh.jams - 0.1)                     # earlier shoves seen this round
        rng_frac = _param(state, "shover_range_pct") / 100.0
        if seen >= 2:
            rng_frac = max(rng_frac, 0.75)
        elif seen >= 1:
            rng_frac = max(rng_frac, 0.45)
        if _param(state, "name_reads"):
            nm = next((p.name for p in state.players if p.team_id == shover_id), "")
            if _looks_like_shover(nm):
                rng_frac = max(rng_frac, 0.85)
        eq = self._range_equity(state, rng_frac)
        k = sum(1 for p in state.active_opponents if p.all_in or p.bet > bb)
        if k >= 2:                                         # N13 multiway discount
            eq = eq ** (1 + 0.6 * (k - 1))
        need = pot_odds(state.to_call, state.pot) + _param(state, "shove_margin") + 0.04 * len(behind)
        return Call() if eq > need else Fold()

    def _preflop_score(self, state):
        """Day-1 Chen-score preflop. v4 uses it only for Omaha / Pineapple variants."""
        bb = state.big_blind
        m = _mode(state)
        shift = (1.0 - _param(state, "open_scale")) * 3.0        # open_scale 0.7 ~ +1 Chen
        score = self._pre_score(state) - self.S(state, "tight") - shift - m["tight"]
        n = len(state.players)
        live = [p for p in state.players if p.stack > 0 or p.all_in]
        # Seats left to act after us (0 = button). Late position plays wider.
        pos = state.position
        after = (n - pos) % n if pos != 0 else 0
        # N1: wider late opens (scorecard P4: CO/BTN raise-first-in 14% vs 30-55% target)
        late_bonus = {0: 2.5, 1: 1.5, 2: 0.5}.get(after, 0.0) if pos not in (1, 2) else 0.3
        if len(live) <= 3:
            late_bonus += 1.0
        raises = [a for a in state.history if a["street"] == "preflop" and a["action"] == "raise"]
        limpers = sum(1 for a in state.history if a["street"] == "preflop" and a["action"] == "call")
        cb_bb = state.current_bet / bb

        if m.get("jam") and state.variant in HOLDEM_LIKE and state.can_raise and not raises:
            if pos == 1:
                jfrac = 0.40
            elif pos == 2:
                jfrac = 0.0
            else:
                jfrac = {0: 0.40, 1: 0.30, 2: 0.22}.get(after, 0.15)
            if jfrac and _top_frac(state.hole) <= jfrac:
                return Raise(int(state.max_raise_to))
            if pos != 2:                      # push/fold: no small opens that fold to a 3-bet
                return Check() if state.can_check else Fold()

        if not raises:
            if score + late_bonus >= 8.0:
                size = (self.S(state, "open") + limpers) * bb * self.rng.uniform(0.95, 1.08)
                return Raise(int(max(state.min_raise_to, min(size, state.max_raise_to)))) \
                    if state.can_raise else Call()
            if state.can_check:
                return Check()
            if state.to_call <= bb // 2 and score >= 6:  # complete small blind
                return Call()
            return Fold()

        raiser = self.opp(raises[-1]["team_id"])
        loose = raiser.pfr_r > 0.30
        nit = raiser.pfr_r < 0.08 and raiser.hands > 30
        adj = (-1.5 if loose else 0.0) + (1.5 if nit else 0.0)
        my_stack = state.my_stack + state.my_player.bet
        frac_stack = state.to_call / max(1, state.my_stack)

        if (m.get("jam") and state.variant in HOLDEM_LIKE and state.can_raise
                and len(raises) == 1 and not (cb_bb >= 20 or frac_stack > 0.4)):
            if _top_frac(state.hole) <= (0.20 if loose else 0.15):
                return Raise(int(state.max_raise_to))

        # Exploit frequent shovers: call with any hand that beats their wide range.
        shover_id = raises[-1]["team_id"]
        sh = self.opp(shover_id)
        if (_param(state, "anti_shove") and state.variant in HOLDEM_LIKE
                and (cb_bb >= 20 or frac_stack > 0.4)):
            # R2 fix: every shove (20+ bb or 40%+ of our stack) gets an equity check
            # against the shover's estimated range. Unknown shover = top 30%;
            # widen after we have seen them shove before.
            others_in = [p for p in state.active_opponents if p.team_id != shover_id
                         and p.bet > bb and p.bet >= state.current_bet * 0.5]
            if not others_in:  # nobody else has called the shove
                behind = [p for p in state.active_opponents if p.team_id != shover_id
                          and not p.all_in and p.bet < state.current_bet]
                seen = max(0.0, sh.jams - 0.1)              # earlier shoves seen this round
                rng_frac = 0.30 if seen < 1 else (0.60 if seen < 2 else 0.85)
                if _param(state, "name_reads"):
                    nm = next((p.name for p in state.players if p.team_id == shover_id), "")
                    if _looks_like_shover(nm):
                        rng_frac = max(rng_frac, 0.85)
                eq = self._range_equity(state, rng_frac)
                # N13: more than one opponent already all-in (or committed) means a
                # multiway pot; heads-up range equity overstates our chances badly.
                k = sum(1 for p in state.active_opponents if p.all_in or p.bet > bb)
                if k >= 2:
                    eq = eq ** (1 + 0.6 * (k - 1))
                need = pot_odds(state.to_call, state.pot) + _param(state, "shove_margin") \
                    + 0.04 * len(behind)
                return Call() if eq > need else Fold()

        if len(raises) >= 2 or cb_bb >= 9:            # facing a 3-bet or more
            if score >= 15 + adj * 0.5:
                return self._raise_to(state, 10.0) or Call()   # jam
            if score >= 12 + adj * 0.5 and frac_stack < 0.35:
                return Call()
            if score >= 11.5 and loose and frac_stack < 0.6:
                return Call()
            return Fold()

        if cb_bb >= 20 or frac_stack > 0.5:           # big raise or shove
            need = 12 + adj
            return Call() if score >= need else Fold()

        if m["jam3"] and score >= 13 + adj * 0.5 and state.can_raise:
            return self._raise_to(state, 10.0)        # gamble mode: 3-bet all-in
        if score >= 11.5 + adj * 0.5 + m["three_bet"]:  # 3-bet for value
            size = state.current_bet * self.rng.uniform(2.8, 3.5) + limpers * bb
            return Raise(int(max(state.min_raise_to, min(size, state.max_raise_to)))) \
                if state.can_raise else Call()
        call_need = 9.0 + adj - late_bonus * 0.5 + max(0.0, cb_bb - 3.5) * 0.4
        # N2: defend the big blind wider vs one raise (scorecard P8: BB folds 81% to steals).
        # We close the action and already have 1 bb in, so the price is good.
        if len(raises) == 1 and state.my_player.bet == bb and cb_bb <= 4.0:
            call_need -= 1.5
        if score >= call_need and state.to_call <= 0.15 * my_stack:
            return Call()
        if state.can_check:
            return Check()
        return Fold()

    # ---------------------------------------------------------- postflop
    def _strong_made(self, state) -> bool:
        """N11: hands worth a big turn/river pot: straight or better, a set, or two pair
        that uses both hole cards. One pair or board-heavy two pair is not."""
        try:
            name = hand_name(state.hole, state.board, state.variant)
        except Exception:
            return False
        if name in ("Straight", "Flush", "Full House", "Four of a Kind", "Straight Flush"):
            return True
        hr = [c[0] for c in state.hole]
        br = [c[0] for c in state.board]
        if state.variant == "plo":
            # set: a pocket pair whose rank is on the board
            if name == "Three of a Kind":
                return any(hr.count(r) >= 2 and r in br for r in set(hr))
            if name == "Two Pair":
                return sum(1 for r in set(hr) if r in br) >= 2 and len(set(br)) == len(br)
            return False
        if name == "Three of a Kind":
            return hr[0] == hr[1]
        if name == "Two Pair":
            return hr[0] != hr[1] and hr[0] in br and hr[1] in br
        return False

    def _nut_frac(self, state, budget_s=0.10):
        """D2-NUT: fraction of opponent holdings that beat us on the current board.
        Holdem family: every 2-card combo; PLO: random 4-card hands. None if out of time."""
        var = VARIANTS[state.variant]
        hole, board = parse_many(state.hole), parse_many(state.board)
        if len(board) < 3:
            return None
        if len(hole) == 3:          # crazy pineapple before the discard: best kept pair
            hole = max(([hole[0], hole[1]], [hole[0], hole[2]], [hole[1], hole[2]]),
                       key=lambda k: var.evaluate(k, board))
        known = set(hole) | set(board)
        deck = [c for c in full_deck(var.short_deck) if c not in known]
        mine = var.evaluate(hole, board)
        end = time.perf_counter() + budget_s
        beat = n = 0
        if var.omaha:
            for i in range(800):
                if (i & 31) == 0 and time.perf_counter() > end:
                    return None if n < 200 else beat / n
                if var.evaluate(self.rng.sample(deck, 4), board) > mine:
                    beat += 1
                n += 1
            return beat / n
        L = len(deck)
        for i in range(L):
            a = deck[i]
            if time.perf_counter() > end:
                return None
            for j in range(i + 1, L):
                if var.evaluate([a, deck[j]], board) > mine:
                    beat += 1
                n += 1
        return beat / n if n else None

    def _postflop(self, state):
        street = _eff_street(state)
        opps = state.active_opponents
        n_opp = max(1, len(opps))
        eq = self._equity(state, n_opp)
        fold_rate = sum(self.opp(o.team_id).ftb for o in opps) / max(1, len(opps))
        station = fold_rate < 0.28
        m = _mode(state)
        bluff_freq = _param(state, "bluff_freq") * self.S(state, "bluff") + m["bluff"]
        if m.get("lockdown"):
            # Protect a lead: no bluffs, no thin calls. Monsters only.
            strong = self._strong_made(state) or eq > 0.85
            if state.to_call > 0:
                return Call() if strong else Fold()
            return (self._raise_to(state, 0.5) or Check()) if strong and state.can_raise else Check()

        if state.to_call > 0:
            agg_id = self._last_aggressor(state, state.street)
            o = self.opp(agg_id) if agg_id else Opp()
            # Range adjustment: passive players' bets are strong.
            if o.af < 0.8:
                eq *= 0.82
            elif o.af > 2.5 or o.pfr_r > 0.35:
                eq = min(1.0, eq * 1.12)
            bet_frac = state.to_call / max(1, state.pot - state.to_call)
            if bet_frac > 1.0:
                eq *= 0.94  # overbets from unknowns lean strong
            # N6: a river bet of 40%+ pot almost never loses to ace-high or a board-only
            # pair. Equity vs random hands overrates these. Fold hands that do not use a
            # hole card (pocket pair or a hole rank on the board) and are not a straight+.
            if street == "river" and bet_frac >= 0.4 and state.variant in HOLDEM_LIKE:
                hr = [c[0] for c in state.hole]
                uses_hole = hr[0] == hr[1] or any(c[0] in hr for c in state.board)
                if not uses_hole and hand_name(state.hole, state.board, state.variant) in (
                        "High Card", "Pair", "Two Pair", "Three of a Kind", "Trips"):
                    return Check() if state.can_check else Fold()
            need = pot_odds(state.to_call, state.pot) + _param(state, "call_margin") + m["margin"] \
                + self.S(state, "margin")
            raise_thr = 0.72 + 0.06 * (n_opp - 1) + m["value"]
            late = street in ("turn", "river")
            # D2-NUT: facing a re-raise on the turn/river, raise again only with the
            # near-nuts (<= 3% of holdings beat us); otherwise no raise, and the
            # vs-random equity is discounted vs a re-raiser.
            if late:
                try:
                    n_r = sum(1 for a in state.history
                              if a.get("street") == state.street and a.get("action") == "raise")
                    if n_r >= 2:
                        nf = self._nut_frac(state)
                        if nf is not None and nf > 0.03:
                            return Call() if eq * 0.6 >= pot_odds(state.to_call, state.pot) \
                                else Fold()
                except Exception:
                    pass
            if state.variant == "plo" and state.can_raise and self._strong_made(state) \
                    and eq > 0.60 + 0.04 * (n_opp - 1):
                return self._raise_to(state, 1.0) or Call()
            if eq > raise_thr and state.can_raise and (not late or self._strong_made(state)):
                return self._raise_to(state, 0.9 if not station else 1.1) or Call()
            # Pot committed: little behind relative to pot.
            if state.my_stack - state.to_call < 0.25 * state.pot and eq > need - 0.04:
                return Call()
            if eq > need:
                return Call()
            return Fold()

        # Checked to us (or we act first).
        value_thr = 0.60 + 0.07 * (n_opp - 1) + m["value"]
        if state.variant == "plo":
            value_thr -= 0.05
            if self._strong_made(state) and state.can_raise:
                return self._raise_to(state, 0.75) or Check()
        if eq > value_thr:
            if eq > 0.88 and self.rng.random() < self.S(state, "trap") and not station:
                return Check()
            frac = self.S(state, "station_value") if station else self.S(state, "value")
            if street in ("turn", "river") and not self._strong_made(state):
                frac = min(frac, 0.45)   # N11: one pair bets small; callers here have it
            return self._raise_to(state, frac)
        if n_opp == 1 and not station and state.can_raise:
            we_aggressed = self._last_aggressor(state, "preflop") == state.players[state.me].team_id
            p = bluff_freq * (fold_rate / 0.45)
            if we_aggressed and street == "flop":
                p += 0.15
            if street == "river" and eq < 0.25:
                p *= 0.8
            elif 0.35 <= eq <= value_thr and street != "river":
                p += 0.1  # semi-bluff with real equity
            if self.rng.random() < min(0.8, p):
                return self._raise_to(state, self.S(state, "cbet"))
        return Check()
