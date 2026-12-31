"""Soundtrack for the land example: wind, grass, footfalls locked to the gait, breath, birds, score.
usage: python sound.py            -> build/soundtrack.wav (48 kHz stereo)"""
from synth import *
from synth import rng

RATE, WEIGHT, GROUND = 1.9, .6, "grass"                       # same step rate as animal.gait()
FEET = (0, .5)                                                # trot: diagonal pairs; walk: (0, .25, .5, .75)
RUN = T0["run"]


def compose():
    t = np.arange(N) / SR
    dry, air, music = Mix(), Mix(), Mix()
    # --- wind that breathes, and grass brushing past once we see through its eyes
    gust = .55 + .30 * np.sin(2 * np.pi * .11 * t) + .15 * np.sin(2 * np.pi * .27 * t + 1)
    for c in (0, 1):
        w = filt(noise(DUR, .6), "bandpass", [140, 900]); air.b[:, c] += w[:N] / np.abs(w).max() * gust * .30
        r = filt(noise(DUR, .2), "bandpass", [2200, 7500])[:N]
        air.b[:, c] += r / np.abs(r).max() * seg(t, [(0, .05), (RUN, .10), (RUN + 5, .12), (RUN + 9, .30), (RUN + 16, .28), (RUN + 21, .05), (DUR, .03)]) * (.6 + .4 * np.sin(2 * np.pi * RATE * t) ** 2)
    # --- footfalls; the pace follows the shot: trot, run, then it stops to look
    at, s = .1, 0
    while at < RUN + 21:
        pace = np.interp(at - RUN, [5, 8, 16, 20.5], [1, 1.55, 1.55, .6])
        g = .10 + .16 * smooth(1.5, 4, at) if at < RUN else .34
        dry.add(step_sound(WEIGHT, GROUND), at, g * rng.uniform(.75, 1.1), .25 * (-1) ** s)
        at += (FEET[1] - FEET[0]) / (RATE * pace); s += 1
    # --- its breath, close, only when we are inside
    at = RUN + .6
    while at < DUR - 2:
        q = np.interp(at - RUN, [0, 7, 16, 22], [.95, .42, .40, 1.3])
        dry.add(breath(q * .5, 1300, True), at, .035); dry.add(breath(q * .55, 900), at + q * .5, .07); at += q
    # --- heart as we enter the eye
    for b in (RUN - 2.6, RUN - 1.7, RUN - .8, RUN + .1):
        dry.add(heartbeat(), b, .62)
    dry.add(whoosh(2.0, 90, 900, .86), RUN - 1.75, .36)
    # --- birds near and far, and the voice of the companion: two soft barks
    for i in range(13):
        dry.add(bird(i % 5), rng.uniform(.5, DUR - 2.5), rng.uniform(.015, .05), rng.uniform(-.9, .9))
    for at in (RUN + 2.2, RUN + 2.75):
        dry.add(call([(0, 420), (.2, 760), (1, 380)], .20, harm=16, pulse=70, bright=.7), at, .13, -.5)
    # --- score: D minor opens into D major when the light is found
    for notes, at, d, a, r_, g, br_ in (((38, 50, 57), 0, 6.0, 2.0, 1.8, .22, 420), ((38, 50, 57, 62, 65, 69), RUN - .4, 6.0, 1.4, 1.6, .28, 800),
                                        ((34, 46, 53, 62, 65, 69), RUN + 4.6, 5.0, 1.0, 1.4, .30, 950), ((41, 48, 57, 60, 65, 72), RUN + 8.6, 5.0, 1.0, 1.4, .33, 1200),
                                        ((43, 50, 58, 62, 67, 74), RUN + 12.6, 4.6, 1.0, 1.4, .34, 1400), ((38, 50, 57, 62, 66, 69, 74), RUN + 16.2, 7.0, 1.0, 3.0, .46, 1500)):
        music.add(pad([NOTE(n) for n in notes], min(d, DUR - at), a, r_, br_, int(at * 10)), at, g)
    for n, at, g in ((74, 5.35, .12), (69, 6.2, .10), (77, 7.4, .11), (76, 8.6, .11), (72, 10.0, .11), (77, 13.8, .12), (81, 15.0, .12), (79, 17.8, .12), (74, 19.2, .11), (78, 21.4, .15), (81, 22.4, .14), (86, 23.6, .14)):
        music.add(bell(n), at, g, .25 * np.sin(n))
    for at, g in ((RUN, .7), (RUN + 5, .4), (RUN + 8.6, .55), (RUN + 10.6, .4), (RUN + 12.6, .55), (RUN + 14.6, .45), (RUN + 16.2, .85)):
        music.add(drum(), at, g * .6)
    out = air.b + reverb(dry.b, 1.2, 5000, .02, .22)[:N] + reverb(music.b, 2.8, 6000, .02, .35)[:N] * .55
    return master(out, [(0, .75), (RUN, .85), (RUN + 8, 1.0), (RUN + 16.2, 1.3), (DUR, .9)])


if __name__ == "__main__":
    write(compose())
