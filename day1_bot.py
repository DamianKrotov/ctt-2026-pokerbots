"""ApexBot: exploitative 6-max bot for CQG PokerBots.

Design (from past competition winners and the research behind them):
  * Opponent modeling, not a solver. Winning field-play bots track each
    opponent's VPIP / PFR / aggression / fold-to-bet and play a best response.
    A CFR blueprint does not fit a 22-minute round, 1 s decisions and one file.
  * Tight, position-aware preflop (Chen score), with raise sizes that grow
    with limpers. Ranges widen against loose raisers and tighten against nits.
  * Postflop equity from Monte Carlo, then adjusted for the bettor's range:
    a passive player's bet means strength, a maniac's bet means less.
  * Value-bet bigger into calling stations; bluff only heads-up, only into
    players who fold often, never into stations.
  * Variance: every process draws its own "style" at start-up from the OS
    random source, and every decision mixes its sizes. Two teams running this
    file play measurably different strategies, and neither is predictable.

Stays inside the rules: stdlib only, single file, Bot subclass named MyBot,
fast decisions (adaptive Monte Carlo budget, ~150-300 ms).
"""
from __future__ import annotations

import random
import time

from pokerbots import Bot, Call, Check, Fold, Raise
from pokerbots.cards import fmt, full_deck, parse_many
from pokerbots.engine.variants import VARIANTS
from pokerbots.helpers import equity, hand_name, pot_odds

LIVE_PARAMETERS = {
    "tightness": {"type": "number", "label": "Preflop tightness shift (Chen points)",
                  "min": -2.0, "max": 2.0, "default": -1.0},
    "aggression": {"type": "number", "label": "Bet size multiplier",
                   "min": 0.7, "max": 1.4, "default": 1.0},
    "bluff_freq": {"type": "number", "label": "Bluff frequency vs folders",
                   "min": 0.0, "max": 0.9, "default": 0.0},
    "call_margin": {"type": "number", "label": "Extra equity needed to call",
                    "min": -0.05, "max": 0.10, "default": 0.08},
    "randomize": {"type": "boolean", "label": "Per-process random style", "default": True},
    "anti_shove": {"type": "boolean", "label": "Call wider vs frequent shovers", "default": True},
    "shove_margin": {"type": "number", "label": "Extra equity needed to call a shover",
                     "min": -0.05, "max": 0.10, "default": -0.03},
    "shove_top_pct": {"type": "number",
                      "label": "Shove top X% of hands, fold the rest (0 = off)",
                      "min": 0, "max": 100, "default": 0},
    "name_reads": {"type": "boolean", "label": "Treat players named like shovers (ShoveAllIn) as any-two shovers",
                   "default": True},
    "mode": {"type": "choice",
             "label": "Play style (aggressive / gamble / jam = more variance to climb)",
             "options": ["standard", "aggressive", "gamble", "jam"], "default": "jam"},
}

# One switch that moves many knobs at once. "gamble" is for chasing the
# leaderboard late in a round: wider ranges, bigger bets, light 3-bet jams.
MODES = {
    "standard":   {"tight": 0.0, "agg": 1.00, "bluff": 0.00, "margin": 0.00, "three_bet": 0.0,
                   "value": 0.00, "jam3": False},
    "aggressive": {"tight": -1.5, "agg": 1.25, "bluff": 0.20, "margin": -0.02, "three_bet": -0.5,
                   "value": -0.05, "jam3": False},
    "gamble":     {"tight": -2.5, "agg": 1.40, "bluff": 0.35, "margin": -0.04, "three_bet": -1.0,
                   "value": -0.08, "jam3": True},
    # N9 "jam": like the round leaders, get the chips in before the flop, but with a
    # range: open all-in first in (top 10% early .. 30% button/SB), re-shove over one
    # raise with the top 8-12%. Starter-style bots call a 100 bb shove with any hand
    # that has 50% equity vs random, so a strong shoving range is ahead when called.
    "jam":        {"tight": 0.0, "agg": 1.00, "bluff": 0.0, "margin": -0.04, "three_bet": 0.0,
                   "value": 0.04, "jam3": False, "jam": True},   # N11: variance preflop only
}

RANKS = "23456789TJQKA"
HOLDEM_LIKE = ("nlhe", "red_river", "short_deck")


# N8: the Day-1 field has a pure shove bot ("ShoveAllIn", round-2 leader). Tables reshuffle
# every 2-3 hands, so we rarely see it shove twice. Read its name instead.
SHOVER_WORDS = ("shove", "allin", "jam", "pushbot")


def _looks_like_shover(name) -> bool:
    n = "".join(ch for ch in str(name or "").lower() if ch.isalnum())
    return any(w in n for w in SHOVER_WORDS)


def _mode(state) -> dict:
    return MODES.get(_param(state, "mode"), MODES["standard"])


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


def _top_frac(hole) -> float:
    """Share of all starting hands at least as strong as this one (0.01 = top 1%)."""
    try:
        return TOP_FRAC[_pf_key(hole)]
    except Exception:
        return 1.0


class Opp:
    """Running stats with priors, so a few hands don't swing the model."""
    __slots__ = ("hands", "vpip", "pfr", "aggr", "pas", "faced", "folds", "jams")

    def __init__(self):
        self.hands, self.vpip, self.pfr = 6.0, 1.5, 0.9      # prior: 25% / 15%
        self.aggr, self.pas = 2.0, 2.0                       # prior AF = 1
        self.faced, self.folds = 4.0, 1.6                    # prior fold-to-bet 40%
        self.jams = 0.1                                      # preflop raises to 20+ BB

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
        }
        self.flat = {"tight": 0.0, "open": 2.7, "value": 0.66, "station_value": 0.95,
                     "bluff": 1.0, "cbet": 0.45, "trap": 0.08, "margin": 0.0}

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
            for p in result.players:
                self.opp(p["team_id"]).hands += 1
            for a in result.history:
                tid, act, st = a["team_id"], a["action"], a["street"]
                o = self.opp(tid)
                if st == "preflop":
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

    def _range_equity(self, state, frac, budget_s=0.25):
        """Equity heads-up vs a "top frac of hands" range (Chen order)."""
        var = VARIANTS[state.variant]
        hole, board = parse_many(state.hole), parse_many(state.board)
        known = set(hole) | set(board)
        deck = [c for c in full_deck(var.short_deck) if c not in known]
        need = max(0, 5 - len(board))
        cut = chen_cut(frac)
        won = n = 0.0
        tries = 0
        end = time.perf_counter() + budget_s
        while n < 800 and tries < 40000:
            tries += 1
            if (tries & 63) == 0 and time.perf_counter() > end:
                break
            draw = self.rng.sample(deck, need + 2)
            a, b = draw[0], draw[1]
            if CHEN_INT.get((a, b) if a < b else (b, a), 0) < cut:
                continue
            full = board + draw[2:]
            mine, theirs = var.evaluate(hole, full), var.evaluate([a, b], full)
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
        # Omaha / Pineapple: map equity vs 1 random hand onto the Chen scale.
        eq = self._equity(state, 1)
        return (eq - 0.5) * 40 + 7

    def _preflop(self, state):
        bb = state.big_blind
        # N10: one-switch push/fold. Shove every hand in the top X% (by Chen score),
        # fold the rest. Facing someone else's shove, the equity check below decides.
        pct = _param(state, "shove_top_pct") or 0
        if pct > 0 and state.variant in HOLDEM_LIKE:
            facing_shove = state.current_bet >= 20 * bb or state.to_call > 0.4 * max(1, state.my_stack)
            if not facing_shove:
                if _top_frac(state.hole) <= pct / 100.0:
                    return Raise(int(state.max_raise_to)) if state.can_raise else Call()
                return Check() if state.can_check else Fold()
        m = _mode(state)
        score = self._pre_score(state) - self.S(state, "tight") - _param(state, "tightness") \
            - m["tight"]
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
        if name == "Three of a Kind":
            return hr[0] == hr[1]
        if name == "Two Pair":
            return hr[0] != hr[1] and hr[0] in br and hr[1] in br
        return False

    def _postflop(self, state):
        opps = state.active_opponents
        n_opp = max(1, len(opps))
        eq = self._equity(state, n_opp)
        fold_rate = sum(self.opp(o.team_id).ftb for o in opps) / max(1, len(opps))
        station = fold_rate < 0.28
        m = _mode(state)
        bluff_freq = _param(state, "bluff_freq") * self.S(state, "bluff") + m["bluff"]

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
            if state.street == "river" and bet_frac >= 0.4 and state.variant in HOLDEM_LIKE:
                hr = [c[0] for c in state.hole]
                uses_hole = hr[0] == hr[1] or any(c[0] in hr for c in state.board)
                if not uses_hole and hand_name(state.hole, state.board, state.variant) in (
                        "High Card", "Pair", "Two Pair", "Three of a Kind", "Trips"):
                    return Check() if state.can_check else Fold()
            need = pot_odds(state.to_call, state.pot) + _param(state, "call_margin") + m["margin"] \
                + self.S(state, "margin")
            raise_thr = 0.72 + 0.06 * (n_opp - 1) + m["value"]
            late = state.street in ("turn", "river")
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
        if eq > value_thr:
            if eq > 0.88 and self.rng.random() < self.S(state, "trap") and not station:
                return Check()
            frac = self.S(state, "station_value") if station else self.S(state, "value")
            if state.street in ("turn", "river") and not self._strong_made(state):
                frac = min(frac, 0.45)   # N11: one pair bets small; callers here have it
            return self._raise_to(state, frac)
        if n_opp == 1 and not station and state.can_raise:
            we_aggressed = self._last_aggressor(state, "preflop") == state.players[state.me].team_id
            p = bluff_freq * (fold_rate / 0.45)
            if we_aggressed and state.street == "flop":
                p += 0.15
            if state.street == "river" and eq < 0.25:
                p *= 0.8
            elif 0.35 <= eq <= value_thr and state.street != "river":
                p += 0.1  # semi-bluff with real equity
            if self.rng.random() < min(0.8, p):
                return self._raise_to(state, self.S(state, "cbet"))
        return Check()
