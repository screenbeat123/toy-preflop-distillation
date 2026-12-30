"""Heads-up preflop game, vectorised CFR+ solver with node locks, best responses.

Game (chip EV, no ante, effective stack S bb, SB = button):
  SB: fold | limp | raise to 2bb | jam
    after limp  BB: check -> flop | iso to 4bb | jam
        after iso   SB: fold | call -> flop | jam;  after SB jam BB: fold | call
        after BB jam SB: fold | call
    after 2bb   BB: fold | call -> flop | jam;  after BB jam SB: fold | call
    after jam   BB: fold | call
Postflop is not played. A flop is settled with an equity-realisation model:
SB (in position) gets share = e*R_SB / (e*R_SB + (1-e)*R_BB) of the pot,
where e is SB's all-in equity. All-ins are settled at equity.
Hands are the 169 preflop classes with card-removal weights (compatible combo pairs).
"""
from dataclasses import dataclass, field

import numpy as np

SB_BLIND, BB_BLIND = 0.5, 1.0
RAISE_TO, ISO_TO = 2.0, 4.0
R_SB, R_BB = 1.0, 0.85

SB_NODES = ("root", "vs_iso", "vs_jam_after_limp", "vs_3bet_jam")
BB_NODES = ("bb_vs_limp", "bb_vs_2bb", "bb_vs_jam", "bb_vs_rejam")


@dataclass
class Node:
    name: str
    player: int = -1                 # 0 = SB, 1 = BB, -1 = terminal
    actions: tuple = ()
    children: list = field(default_factory=list)
    sb_in: float = 0.0
    bb_in: float = 0.0
    kind: str = ""                   # terminal: fold_sb | fold_bb | allin | flop


def build_tree(stack, push_fold=False):
    S = float(stack)
    if push_fold:
        if S <= BB_BLIND:
            raise ValueError(f"push/fold requires stack > {BB_BLIND}, got {stack}")
    elif S <= ISO_TO:
        raise ValueError(f"full tree requires stack > {ISO_TO}, got {stack}")
    nodes = []

    def add(node):
        nodes.append(node)
        return len(nodes) - 1

    def decision(name, player, actions, sb_in, bb_in):
        idx = add(Node(name, player, tuple(actions), [], sb_in, bb_in))
        return idx

    def terminal(kind, sb_in, bb_in):
        return add(Node(kind, -1, (), [], sb_in, bb_in, kind))

    root = decision("root", 0, ("fold", "jam") if push_fold else ("fold", "limp", "raise2", "jam"), SB_BLIND, BB_BLIND)
    kids = [terminal("fold_sb", SB_BLIND, BB_BLIND)]
    if not push_fold:
        bl = decision("bb_vs_limp", 1, ("check", "iso", "jam"), BB_BLIND, BB_BLIND)
        si = decision("vs_iso", 0, ("fold", "call", "jam"), BB_BLIND, ISO_TO)
        bj2 = decision("bb_vs_rejam", 1, ("fold", "call"), S, ISO_TO)
        nodes[bj2].children = [terminal("fold_bb", S, ISO_TO), terminal("allin", S, S)]
        nodes[si].children = [terminal("fold_sb", BB_BLIND, ISO_TO), terminal("flop", ISO_TO, ISO_TO), bj2]
        sjl = decision("vs_jam_after_limp", 0, ("fold", "call"), BB_BLIND, S)
        nodes[sjl].children = [terminal("fold_sb", BB_BLIND, S), terminal("allin", S, S)]
        nodes[bl].children = [terminal("flop", BB_BLIND, BB_BLIND), si, sjl]
        br = decision("bb_vs_2bb", 1, ("fold", "call", "jam"), RAISE_TO, BB_BLIND)
        sjr = decision("vs_3bet_jam", 0, ("fold", "call"), RAISE_TO, S)
        nodes[sjr].children = [terminal("fold_sb", RAISE_TO, S), terminal("allin", S, S)]
        nodes[br].children = [terminal("fold_bb", RAISE_TO, BB_BLIND), terminal("flop", RAISE_TO, RAISE_TO), sjr]
        kids += [bl, br]
    bj = decision("bb_vs_jam", 1, ("fold", "call"), S, BB_BLIND)
    nodes[bj].children = [terminal("fold_bb", S, BB_BLIND), terminal("allin", S, S)]
    kids.append(bj)
    nodes[root].children = kids
    return nodes


def flop_share(e):
    return e * R_SB / (e * R_SB + (1.0 - e) * R_BB)


class Game:
    """One stack depth: tree plus SB payoff matrices (weighted by combo pairs) at terminals."""

    def __init__(self, stack, equity, pairs, push_fold=False):
        self.stack = stack
        self.nodes = build_tree(stack, push_fold)
        self.W = pairs.astype(np.float64)
        self.total = self.W.sum()
        self.index = {n.name: i for i, n in enumerate(self.nodes) if n.player >= 0}
        self.WU = {}
        for i, n in enumerate(self.nodes):
            if n.player >= 0:
                continue
            if n.kind == "fold_sb":
                U = np.full((169, 169), -n.sb_in)
            elif n.kind == "fold_bb":
                U = np.full((169, 169), n.bb_in)
            elif n.kind == "allin":
                U = stack * (2 * equity - 1)
            else:  # flop, equal contributions
                pot = n.sb_in + n.bb_in
                U = pot * flop_share(equity) - n.sb_in
            self.WU[i] = self.W * U

    def decisions(self, player=None):
        return [i for i, n in enumerate(self.nodes) if n.player >= 0 and (player is None or n.player == player)]


class Solver:
    """Vectorised CFR+ (alternating updates, linear averaging). `locks` maps node name -> (169, nA) strategy."""

    def __init__(self, game, locks=None):
        self.g = game
        self.locks = {game.index[k]: v for k, v in (locks or {}).items()}
        self.regret = {i: np.zeros((169, len(game.nodes[i].actions))) for i in game.decisions() if i not in self.locks}
        self.avg = {i: np.zeros_like(r) for i, r in self.regret.items()}

    def current(self, i):
        if i in self.locks:
            return self.locks[i]
        pos = self.regret[i]
        s = pos.sum(axis=1, keepdims=True)
        return np.where(s > 0, pos / np.where(s > 0, s, 1), 1.0 / pos.shape[1])

    def average(self):
        out = {}
        for i in self.g.decisions():
            if i in self.locks:
                out[i] = self.locks[i]
                continue
            a = self.avg[i]
            s = a.sum(axis=1, keepdims=True)
            out[i] = np.where(s > 0, a / np.where(s > 0, s, 1), 1.0 / a.shape[1])
        return out

    def _cfr(self, i, r_sb, r_bb, me, t):
        n = self.g.nodes[i]
        if n.player < 0:
            return self.g.WU[i] @ r_bb if me == 0 else -(self.g.WU[i].T @ r_sb)
        sigma = self.current(i)
        if n.player == me:
            # own reach does not change counterfactual values, but it weights the average strategy
            if me == 0:
                vals = np.stack([self._cfr(c, r_sb * sigma[:, a], r_bb, me, t) for a, c in enumerate(n.children)], axis=1)
            else:
                vals = np.stack([self._cfr(c, r_sb, r_bb * sigma[:, a], me, t) for a, c in enumerate(n.children)], axis=1)
            node_v = (sigma * vals).sum(axis=1)
            if i not in self.locks:
                self.regret[i] = np.maximum(self.regret[i] + vals - node_v[:, None], 0.0)
                own = r_sb if me == 0 else r_bb
                self.avg[i] += t * own[:, None] * sigma
            return node_v
        total = 0.0
        for a, c in enumerate(n.children):
            if n.player == 0:
                total = total + self._cfr(c, r_sb * sigma[:, a], r_bb, me, t)
            else:
                total = total + self._cfr(c, r_sb, r_bb * sigma[:, a], me, t)
        return total

    def solve(self, iterations):
        ones = np.ones(169)
        for t in range(1, iterations + 1):
            self._cfr(0, ones, ones, 0, t)
            self._cfr(0, ones, ones, 1, t)
        return self.average()


def evaluate(game, strat, br_player=None, locked=frozenset()):
    """Counterfactual values for the root. If br_player is set, that player best-responds
    at its unlocked nodes (pass strat with locks applied; locked nodes are kept fixed)."""

    def rec(i, r_sb, r_bb, me):
        n = game.nodes[i]
        if n.player < 0:
            return game.WU[i] @ r_bb if me == 0 else -(game.WU[i].T @ r_sb)
        sigma = strat[i]
        if n.player == me:
            vals = np.stack([rec(c, r_sb, r_bb, me) for c in n.children], axis=1)
            if br_player == me and i not in locked:
                return vals.max(axis=1)
            return (sigma * vals).sum(axis=1)
        total = 0.0
        for a, c in enumerate(n.children):
            total = total + (rec(c, r_sb * sigma[:, a], r_bb, me) if n.player == 0 else rec(c, r_sb, r_bb * sigma[:, a], me))
        return total

    ones = np.ones(169)
    me = 0 if br_player is None else br_player
    return rec(0, ones, ones, me).sum() / game.total


def value_and_exploitability(game, strat, locked_nodes=()):
    """SB value of the profile and NashConv/2 over the players' unlocked nodes (bb per hand)."""
    locked = frozenset(locked_nodes)
    v_sb = evaluate(game, strat)
    br_sb = evaluate(game, strat, br_player=0, locked=locked)
    br_bb = evaluate(game, strat, br_player=1, locked=locked)
    return v_sb, ((br_sb - v_sb) + (br_bb + v_sb)) / 2


def node_action_values(game, strat):
    """Per decision node: EV in bb of each action for each hand of the acting player
    (hand-start chip EV, opponent range = reach at that node), plus both reach vectors."""
    out = {}

    def rec(i, r_sb, r_bb, me):
        n = game.nodes[i]
        if n.player < 0:
            return game.WU[i] @ r_bb if me == 0 else -(game.WU[i].T @ r_sb)
        sigma = strat[i]
        if n.player == me:
            if me == 0:
                vals = np.stack([rec(c, r_sb * sigma[:, a], r_bb, me) for a, c in enumerate(n.children)], axis=1)
            else:
                vals = np.stack([rec(c, r_sb, r_bb * sigma[:, a], me) for a, c in enumerate(n.children)], axis=1)
            norm = game.W @ r_bb if me == 0 else game.W.T @ r_sb
            with np.errstate(invalid="ignore", divide="ignore"):
                ev = np.where(norm[:, None] > 1e-12, vals / norm[:, None], np.nan)
            out[i] = {"ev": ev, "r_sb": r_sb.copy(), "r_bb": r_bb.copy(), "opp_mass": norm}
            return (sigma * vals).sum(axis=1)
        total = 0.0
        for a, c in enumerate(n.children):
            total = total + (rec(c, r_sb * sigma[:, a], r_bb, me) if n.player == 0 else rec(c, r_sb, r_bb * sigma[:, a], me))
        return total

    ones = np.ones(169)
    rec(0, ones, ones, 0)
    rec(0, ones, ones, 1)
    return out


def fill_zero_reach(game, strat, locked=frozenset(), threshold=1e-4):
    """Replace frozen CFR+ averages on unreached hands (own reach < threshold)
    with a best response to the opponent's range at that node, bottom-up."""
    out = {i: s.copy() for i, s in strat.items()}
    order = []

    def postorder(i):
        n = game.nodes[i]
        for c in n.children:
            postorder(c)
        if n.player >= 0:
            order.append(i)

    postorder(0)
    for i in order:
        if i == 0 or i in locked:
            continue
        nav = node_action_values(game, out)[i]
        own = nav["r_sb"] if game.nodes[i].player == 0 else nav["r_bb"]
        ev = nav["ev"]
        mask = (own < threshold) & ~np.isnan(ev).any(axis=1)
        if mask.any():
            best = ev[mask].argmax(axis=1)
            out[i][mask] = np.eye(ev.shape[1])[best]
    return out


def one_pass_engine(game, gto, locks):
    """One-pass estimate: GTO at unlocked BB nodes, locks applied, and SB's optimal
    response at vs_3bet_jam against the locked bb_vs_2bb jam range."""
    eng = {i: s.copy() for i, s in gto.items()}
    for name, s in locks.items():
        eng[game.index[name]] = s.copy()
    if "vs_3bet_jam" in game.index:
        i_3b = game.index["vs_3bet_jam"]
        ev_3b = node_action_values(game, eng)[i_3b]["ev"]
        valid = ~np.isnan(ev_3b).any(axis=1)
        if valid.any():
            eng[i_3b][valid] = np.eye(ev_3b.shape[1])[ev_3b[valid].argmax(axis=1)]
    return eng
