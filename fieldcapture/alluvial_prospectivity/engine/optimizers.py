"""Metaheuristic optimisers over the unit hypercube, all budget-bound through an `Objective` (maximisation).

Implemented natively (no SciPy / PySwarms dependency) so that every optimiser obeys the same evaluation
budget, the same random-number stream and the same cancellation check:

  DE         differential evolution, rand/1/bin with dithered F in [0.5, 1] and CR = 0.7
  PSO        global-best particle swarm, inertia 0.7, c1 = c2 = 1.5, velocity clamp 0.25, reflecting walls
  GA         real-coded genetic algorithm: tournament (3), BLX-style blend crossover (0.7), Gaussian mutation, elitism (2)
  Wildcat    wildcatting: random exploratory "wells", the best prospects are stepped out with an adaptive radius
             (grow on success, shrink on failure), dry prospects are abandoned and new wildcats drilled
  DogMating  dog-mating optimisation (see `run_dogmating`)

Dog-mating optimisation is not a single published standard algorithm; the formulation here is our own
canine-breeding metaheuristic, inspired by the social-hierarchy canid optimisers in the literature (the Dingo
Optimisation Algorithm, the Dhole Optimisation Algorithm) and by kennel breeding practice.
"""
from __future__ import annotations

import time

import numpy as np


class Budget(Exception):
    """Evaluation budget spent."""


class Cancelled(Exception):
    """The user cancelled the run."""


class Objective:
    def __init__(self, f, budget, cancel=None, deadline=None):
        self.f, self.B, self.cancel, self.deadline = f, int(budget), cancel, deadline
        self.n, self.best, self.bestg, self.hist, self.trace = 0, -np.inf, None, [], []
        self.timed_out = False

    def __call__(self, g):
        if self.cancel is not None and self.cancel():
            raise Cancelled
        if self.n >= self.B:
            raise Budget
        if self.deadline is not None and self.n >= 1 and time.time() > self.deadline:
            self.timed_out = True                 # the time limit ends the search like the budget: best so far
            raise Budget
        g = np.clip(np.asarray(g, float), 0, 1)
        v = float(self.f(g)); self.n += 1
        if not np.isfinite(v):
            v = -1.0
        if v > self.best:
            self.best, self.bestg = v, g.copy()
        self.hist.append(self.best); self.trace.append(v)
        return v


# ------------------------------------------------------------------------------------------ DE
def _start(rng, pop, D, init):
    """Initial population: the warm-start genomes first (at most pop - 2, so the search still explores), the rest random."""
    P = rng.random((pop, D))
    if init is not None and len(init):
        k = min(len(init), max(1, pop - 2))
        P[:k] = np.clip(np.asarray(init, float)[:k], 0, 1)
    return P


def run_de(obj, D, rng, pop=12, init=None):
    P = _start(rng, pop, D, init); fit = np.array([obj(p) for p in P])
    while True:
        for i in range(pop):
            a, b, c = P[rng.choice([j for j in range(pop) if j != i], 3, replace=False)]
            Fm = rng.uniform(.5, 1.0)
            mutant = np.clip(a + Fm * (b - c), 0, 1)
            cross = rng.random(D) < .7; cross[rng.integers(D)] = True
            trial = np.where(cross, mutant, P[i])
            f = obj(trial)
            if f >= fit[i]:
                P[i], fit[i] = trial, f


# ------------------------------------------------------------------------------------------ PSO
def run_pso(obj, D, rng, pop=12, w=.7, c1=1.5, c2=1.5, vmax=.25, init=None):
    X = _start(rng, pop, D, init); V = rng.uniform(-vmax, vmax, (pop, D))
    pb = X.copy(); pf = np.array([obj(x) for x in X]); gi = int(np.argmax(pf))
    while True:
        r1, r2 = rng.random((pop, D)), rng.random((pop, D))
        V = np.clip(w * V + c1 * r1 * (pb - X) + c2 * r2 * (pb[gi] - X), -vmax, vmax)
        X = X + V
        lo, hi = X < 0, X > 1                                   # reflecting walls
        X[lo], X[hi] = -X[lo], 2 - X[hi]; V[lo | hi] *= -.5; X = np.clip(X, 0, 1)
        for i in range(pop):
            f = obj(X[i])
            if f > pf[i]:
                pb[i], pf[i] = X[i].copy(), f
                if f > pf[gi]:
                    gi = i


# ------------------------------------------------------------------------------------------ GA
def run_ga(obj, D, rng, pop=12, elite=2, pc=.7, init=None):
    P = _start(rng, pop, D, init); fit = np.array([obj(p) for p in P])

    def tour():
        c = rng.choice(pop, 3, replace=False); return P[c[np.argmax(fit[c])]]
    while True:
        order = np.argsort(-fit)
        newP, newF = [P[i].copy() for i in order[:elite]], [fit[i] for i in order[:elite]]
        while len(newP) < pop:
            a, b = tour().copy(), tour().copy()
            if rng.random() < pc:
                gm = rng.uniform(-.5, 1.5, D)                     # blend (BLX-0.5) crossover
                a, b = (1 - gm) * a + gm * b, gm * a + (1 - gm) * b
            for ch in (a, b):
                mut = rng.random(D) < 2.0 / D
                ch[mut] += rng.normal(0, .2, mut.sum())
                ch = np.clip(ch, 0, 1)
                if len(newP) < pop:
                    newP.append(ch); newF.append(obj(ch))
        P, fit = np.array(newP), np.array(newF)


# ------------------------------------------------------------------------------------------ Wildcatting
def run_wildcat(obj, D, rng, pop=12, n_active=4, n_new=2, max_fails=5, init=None):
    n_initial = max(4, pop - 2)
    pros = []
    seeds = list(np.clip(np.asarray(init, float), 0, 1)[:max(1, n_initial - 2)]) if init is not None and len(init) else []
    for g in seeds:                                          # warm start: tuned configurations are the first wells
        pros.append([g.copy(), obj(g), .15, 0])
    for _ in range(n_initial - len(seeds)):
        g = rng.random(D); pros.append([g, obj(g), .25, 0])
    while True:
        pros.sort(key=lambda p: -p[1])
        for p in pros[:n_active]:
            g2 = np.clip(p[0] + rng.normal(0, p[2], D), 0, 1)
            flip = rng.random(D) < p[2] / 4; g2[flip] = 1 - g2[flip]
            f2 = obj(g2)
            if f2 > p[1]:
                p[0], p[1], p[2], p[3] = g2, f2, min(.35, p[2] * 1.2), 0
            else:
                p[2] *= .75; p[3] += 1
        pros = [p for p in pros if p[3] < max_fails and p[2] > .02] or pros[:1]
        for _ in range(n_new):
            g = rng.random(D); pros.append([g, obj(g), .25, 0])


# ------------------------------------------------------------------------------------------ Dog mating
def run_dogmating(obj, D, rng, pop=12, max_age=6, litter=(1, 3), init=None):
    """Dog-mating optimisation (DMO): a kennel-breeding metaheuristic.

    Kennel     `pop` dogs, each a genome with a fitness, a sex and an age; half male, half female.
    Hierarchy  males are ranked by fitness: the best is the alpha (pack leader), the top third are studs.
    Oestrus    in each season a fitness-ranked share of the females comes into heat (better bitches more often).
    Mate choice
               a female in heat is courted by two males drawn by dominance (rank-weighted); the fitter one
               mates (dominance contest).  The alpha may additionally cover any female with probability 0.3.
    Whelping   each mating gives a litter of 1-3 pups.  A pup inherits every gene from the sire or the dam
               (uniform inheritance biased towards the fitter parent), plus "hybrid vigour": a pull of the pup
               towards the alpha in a random share of genes, and point mutations whose size shrinks as the
               kennel matures.
    Inbreeding control
               if the parents are closely related (genome distance below a threshold), the pup is outcrossed
               with an immigrant (a random dog from outside the kennel) to restore diversity.
    Selection  pups compete with the adults of their sex: the kennel keeps the fittest dogs, retired dogs
               (age > max_age) leave unless they are the alpha (the line's champion is kept).
    """
    n_m = pop // 2; n_f = pop - n_m
    sex = np.r_[np.zeros(n_m, int), np.ones(n_f, int)]          # 0 male, 1 female
    G = _start(rng, pop, D, init); fit = np.array([obj(g) for g in G]); age = np.zeros(pop, int)
    season, total_seasons = 0, 1
    thr = .08 * np.sqrt(D)                                     # relatedness threshold (genome distance)
    while True:
        season += 1; total_seasons += 1
        males, females = np.flatnonzero(sex == 0), np.flatnonzero(sex == 1)
        if len(males) == 0 or len(females) == 0:              # demographic collapse: re-balance the sexes
            sex[:] = 0; sex[np.argsort(-fit)[1::2]] = 1; continue
        mrank = males[np.argsort(-fit[males])]; alpha = mrank[0]
        studs = mrank[:max(1, len(mrank) // 3)]
        wm = 1.0 / (1 + np.arange(len(mrank))); wm /= wm.sum()        # dominance weights
        frank = females[np.argsort(-fit[females])]
        p_heat = np.linspace(.9, .4, len(frank))                     # oestrus: fitter females more often
        heat = frank[rng.random(len(frank)) < p_heat]
        if heat.size == 0:
            heat = frank[:1]
        sigma = .25 * (0.97 ** season) + .02                         # mutation shrinks as the kennel matures
        pups, pfit, psex = [], [], []
        for dam in heat:
            c = rng.choice(mrank, 2, replace=len(mrank) < 2, p=wm)
            sire = c[np.argmax(fit[c])]                              # dominance contest
            if rng.random() < .3:
                sire = alpha
            elif rng.random() < .3:
                sire = rng.choice(studs)
            for _ in range(int(rng.integers(litter[0], litter[1] + 1))):
                fs, fd = fit[sire], fit[dam]
                p_sire = .5 if fs == fd else (.65 if fs > fd else .35)
                pup = np.where(rng.random(D) < p_sire, G[sire], G[dam])
                vig = rng.random(D) < .25                            # hybrid vigour towards the alpha
                pup[vig] += rng.random(vig.sum()) * (G[alpha][vig] - pup[vig])
                mut = rng.random(D) < 1.5 / D
                pup[mut] += rng.normal(0, sigma, mut.sum())
                if np.linalg.norm(G[sire] - G[dam]) < thr:           # inbreeding: outcross with an immigrant
                    imm = rng.random(D); mix = rng.random(D) < .5
                    pup[mix] = imm[mix]
                pup = np.clip(pup, 0, 1)
                pups.append(pup); pfit.append(obj(pup)); psex.append(int(rng.random() < .5))
        age += 1
        if pups:
            G = np.vstack([G, pups]); fit = np.r_[fit, pfit]; sex = np.r_[sex, psex]; age = np.r_[age, np.zeros(len(pups), int)]
        champion = int(np.argmax(fit))
        keep = []
        for s_, quota in ((0, n_m), (1, n_f)):
            idx = np.flatnonzero(sex == s_)
            idx = idx[(age[idx] <= max_age) | (idx == champion)]   # retirement
            keep += list(idx[np.argsort(-fit[idx])][:quota])
        keep = np.array(sorted(set(keep) | {champion}))
        while len(keep) < pop:                                      # kennel below strength: buy in new dogs
            g = rng.random(D); G = np.vstack([G, g]); fit = np.r_[fit, obj(g)]
            sex = np.r_[sex, int(np.sum(sex[keep] == 0) > len(keep) / 2)]; age = np.r_[age, 0]
            keep = np.r_[keep, len(G) - 1]
        G, fit, sex, age = G[keep], fit[keep], sex[keep], age[keep]


OPTIMISERS = {'DE': run_de, 'PSO': run_pso, 'GA': run_ga, 'Wildcat': run_wildcat, 'DogMating': run_dogmating}


def optimise(name, f, D, budget, seed, pop=12, cancel=None, deadline=None, init=None):
    obj = Objective(f, budget, cancel, deadline)
    rng = np.random.default_rng(seed)
    try:
        OPTIMISERS[name](obj, D, rng, pop=pop, init=init)
    except Budget:
        pass
    return obj
