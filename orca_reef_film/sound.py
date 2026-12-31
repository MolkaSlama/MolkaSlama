"""The soundtrack of the reef film: turtle, mantas, whale shark, a leap into the air and home again.
usage: python sound.py            -> build/soundtrack.wav (48 kHz stereo)"""
from synth import *
from synth import rng

MANTA, SHARK = T0["swim"] + 6.3, T0["swim"] + 12.6         # the manta passes overhead; the whale shark is near
KELP = T0["swim"] + 7.6                          # down between the corals
DIVE, RISE = T0["swim"] + 11.2, T0["breach"] - 44 / FPS
SWIM = .55                                                 # tail beats per second


# ------------------------------------------------------------------ the score
def compose():
    t = np.arange(N) / SR
    dry, sea, music, air = Mix(), Mix(), Mix(), Mix()
    rise, br, pl = RISE, T0["breach"], T0["plunge"]
    under = seg(t, [(0, 1), (br - .06, 1), (br + .05, 0), (pl - .10, 0), (pl + .05, 1), (DUR, 1)])
    # --- ocean bed
    bed = np.stack([filt(noise(DUR, .9), "lowpass", 420) for _ in range(2)], 1)
    bed /= np.abs(bed).max()
    lap = np.stack([filt(noise(DUR, .5), "bandpass", [300, 1500]) for _ in range(2)], 1); lap /= np.abs(lap).max()
    sw = .55 + .45 * np.sin(2 * np.pi * .17 * t + 1) * np.sin(2 * np.pi * .071 * t)
    deep = seg(t, [(0, .5), (4.3, .7), (10, .75), (14, .45), (19, .55), (rise + 1.8, .9), (br, .9), (DUR, .8)])
    sea.b += bed * (deep * (.7 + .3 * sw) * under)[:, None] * .20
    sea.b += lap * (seg(t, [(0, .16), (4.4, .20), (10, .22), (14, .08), (18.5, .10), (br - .1, .55), (pl, .4), (DUR, .12)]) * sw * under)[:, None] * .55
    # --- heart: slow, then accelerating into the leap
    beats = [.35, 1.5, 2.6, 3.55, 14.9, 16.3, 17.6, 18.65, 19.35, 19.9, 20.3]
    for b in beats:
        g = .9 if b < 4 else .45 if b < 18.5 else .75
        dry.add(heartbeat(), b, g * .62)
    # --- eye opening: soft wet creak, then the dive into the pupil
    dry.add(whoosh(1.3, 160, 620), .30, .16)
    dry.add(filt(bubbles(.5, 30, 500, 1600)[:, 0], "lowpass", 1500), 2.5, .07)
    dry.add(whoosh(2.0, 90, 900, .86), T0["swim"] - 1.75, .42)
    sub = tt(2.6)
    dry.add(np.sin(2 * np.pi * (62 * sub - 6.5 * sub ** 2)) * np.exp(-sub * 1.7) * np.minimum(1, sub / .01), T0["swim"] - .06, .55)
    # --- tail beats
    for i in range(int(14.2 * SWIM * 2)):
        dry.add(whoosh(.9 / (SWIM * 2) + .25, 120, 520, .45), T0["swim"] + i / (SWIM * 2), .17 * rng.uniform(.7, 1), .35 * (-1) ** i)
    # --- calls: mother, calf, bull
    M = orca_call([(0, 620), (.18, 980), (.55, 860), (.8, 1240), (1, 760)], 1.15)
    C = orca_call([(0, 1500), (.3, 2150), (.6, 1750), (1, 2700)], .62, harm=7, bright=1.5, vib=8)
    B = orca_call([(0, 360), (.25, 560), (.7, 500), (.86, 900), (1, 420)], 1.35, harm=22, pulse=42, bright=.8)
    W = orca_call([(0, 900), (.4, 1500), (.65, 1300), (1, 2100)], .9, harm=5, bright=1.2)
    # he is alone: a few soft calls into the blue, one full of joy at the end
    for x, at, g, p in ((M, .55, .15, .1), (W, 5.2, .16, .0), (C, MANTA - 1.5, .13, .15), (W, SHARK - .9, .18, -.1), (M, SHARK + 1.2, .13, .0), (W, pl + 1.5, .24, .0), (C, pl + 2.6, .20, .15)):
        dry.add(x, at, g, p)
    # --- great wings: slow beats that press the water down on us
    for k_, (at, g, p) in enumerate(((MANTA - 1.7, .10, .1), (MANTA - .15, .34, .0), (MANTA + 1.5, .12, -.3), (pl + 1.0, .20, .45), (pl + 2.5, .20, .4))):
        dry.add(whoosh(1.7, 60, 420, .5), at - .8, g, p)
    u_ = tt(5.2)                                                          # the giant: felt more than heard
    dry.add(np.sin(2 * np.pi * 41 * u_ + 1.6 * np.sin(2 * np.pi * .7 * u_)) * np.sin(np.pi * u_ / 5.2) ** 2, SHARK - 2.8, .20)
    # --- the reef: something brushing past, blades brushing past, and the crackle of thousands of tiny shrimps
    fo = seg(t, [(0, 0), (T0["swim"] + 1, .55), (KELP, .8), (KELP + 2.5, 1), (DIVE + 1.5, .5), (RISE + .6, .2), (br - .1, 0), (pl + .4, 0), (pl + 1.2, .8), (DUR, .1)])
    ck = np.zeros(N)
    for _ in range(900):
        i = int(rng.uniform(T0["swim"], DUR - .1) * SR); L = min(90, N - i)
        ck[i:i + L] += rng.normal(size=L) * np.exp(-np.arange(L) / 14) * rng.uniform(.1, 1) ** 2 * fo[i]
    dry.add(filt(ck, "highpass", 2200), 0, .10, np.sin(t * 2.3) * .6)
    for i, at in enumerate((KELP + .3, KELP + 1.0, KELP + 1.9, KELP + 2.6, KELP + 3.5, DIVE + .5, DIVE + 1.7, DIVE + 3.1, RISE + .3, RISE + .9)):
        d = rng.uniform(.6, 1.0); k = np.linspace(0, 1, int(d * SR))
        br_ = sweep_filter(noise(d, .15), 700, 2600, 1.0)[:len(k)]; k = k[:len(br_)]
        br_ = br_ / np.abs(br_).max() * np.sin(np.pi * k ** .7) ** 2 * (.65 + .35 * np.sin(2 * np.pi * rng.uniform(9, 14) * k * d + i))
        dry.add(br_, at, .15 * rng.uniform(.7, 1.1), .7 * (-1) ** i)
    # --- echolocation: slow clicks into the haze, closer among the stalks, the family above him
    for at, r0, r1, g, p in ((KELP + .2, 12, 40, .085, .1), (KELP + 2.2, 18, 60, .070, .0), (DIVE + 1.4, 14, 50, .055, -.55), (DIVE + 2.9, 12, 60, .05, .4)):
        dry.add(filt(clicks(.75, r0, r1), "lowpass", 6500), at, g, p)
    # --- the rise
    dry.add(whoosh(2.1, 110, 2600, .90), br - 1.98, .72)
    dry.add(bubbles(1.9, 170), rise, .24)
    r = tt(1.85)
    dry.add(np.sin(2 * np.pi * (45 * r + 19 * r ** 2)) * (r / 1.85) ** 2, rise, .34)
    # --- BREACH: sound opens up to the full spectrum
    air.add(splash(2.6, 1.3), br - .03, .92)
    tb = tt(1.0)
    blow = filt(noise(1.0, .15), "bandpass", [500, 6500]) * np.minimum(1, tb / .03) * np.exp(-tb * 5.2)
    air.add(blow / np.abs(blow).max(), br + .55, .40, .1)                    # exhale through the blowhole
    wind = np.stack([sweep_filter(noise(4.1, .55), 350, 800, 1.1), sweep_filter(noise(4.1, .55), 420, 700, 1.1)], 1)
    wind /= np.abs(wind).max()
    tw = tt(4.1)
    air.add(wind * (smooth(0, .5, tw) * (1 - smooth(3.7, 4.05, tw)) * (.7 + .3 * np.sin(tw * 3.1)))[:, None], br, .17)
    surf = np.stack([filt(noise(4.1, .45), "bandpass", [180, 3800]) for _ in range(2)], 1); surf /= np.abs(surf).max()
    air.add(surf * (smooth(0, .4, tw) * (1 - smooth(3.7, 4.05, tw)))[:, None], br, .13)
    # drops raining back
    for i in range(170):
        L = int(.010 * SR)
        s = np.sin(2 * np.pi * rng.uniform(1800, 7000) * np.arange(L) / SR) * np.exp(-np.arange(L) / (.0024 * SR))
        air.add(s, br + .3 + rng.uniform(0, 1) ** 2.2 * 2.6, .05 * rng.uniform(.2, 1), rng.uniform(-1, 1))
    # gulls
    for at, g, p, f in ((.75, .070, -.5, 1.0), (1.12, .062, -.45, 1.02), (1.46, .050, -.40, .98), (1.95, .075, .10, 1.10), (2.25, .060, .15, 1.08), (2.75, .055, .6, 1.12), (3.05, .040, .6, 1.1)):
        air.add(orca_call([(0, 900 * f), (.22, 1500 * f), (.6, 1250 * f), (1, 820 * f)], .30, harm=9, bright=1.4, vib=11), br + at, g, p)
    # --- PLUNGE: slam shut into the muffled world
    st = tt(3.2)
    slam = np.sin(2 * np.pi * (30 * st + 48 * (1 - np.exp(-st * 7)) / 7)) * np.exp(-st * 1.9) * np.minimum(1, st / .004)
    dry.add(slam, pl - .04, .95)
    dry.add(filt(splash(2.2, 0), "lowpass", 900), pl - .04, .75)
    dry.add(bubbles(2.6, 230, 180, 1900), pl, .52)
    # --- music, five semitones above the first film: G minor -> G major at the breach
    UP = 5
    ch = [((38, 50, 57), 0, 5.4, 2.0, 1.8, .22, 420), ((38, 50, 57, 62, 64, 69), 4.2, 4.6, 1.6, 1.6, .30, 800),
          ((34, 46, 53, 62, 65, 69), 8.0, 4.2, 1.2, 1.4, .30, 850), ((43, 50, 58, 62, 67), 11.4, 3.6, 1.0, 1.4, .27, 900),
          ((26, 38, 45, 52), 14.0, 5.4, 1.2, 1.2, .26, 350), ((74, 81, 88), 14.6, 4.6, 2.2, 1.6, .055, 2500),
          ((33, 45, 57, 61, 64, 69), rise - .2, 2.15, 1.9, .10, .34, 1300)]
    for notes, at, d, a, r_, g, br_ in ch:
        music.add(pad([NOTE(n + UP - 12 * (n > 70)) for n in notes], d, a, r_, br_, int(at * 10)), at, g)
    music.add(pad([NOTE(n + UP - 12 * (n > 70)) for n in (26, 38, 50, 57, 62, 66, 69, 74, 78)], 2.6, .04, 1.3, 2300, 5), br, .50)
    music.add(pad([NOTE(n + UP - 12 * (n > 70)) for n in (31, 43, 50, 59, 62, 67, 71, 78)], 2.4, .5, .5, 2100, 6), br + 1.75, .46)
    music.add(pad([NOTE(n + UP - 12 * (n > 70)) for n in (26, 38, 50, 57, 62, 66, 69)], 6.0, .10, 4.0, 900, 7), pl - .05, .34)
    # bell-like piano motif
    def bell(n, d=3.0):
        u = tt(d); f = NOTE(n + UP)
        return sum(np.sin(2 * np.pi * f * h * (1 + .0004 * h * h) * u) * np.exp(-u * (1.1 + .8 * h)) * a for h, a in ((1, 1), (2, .45), (3, .18), (4, .10), (5.4, .05))) * np.minimum(1, u / .004)
    for n, at, g in ((69, 4.6, .12), (74, 5.4, .11), (77, 6.4, .12), (81, 8.2, .13), (79, 9.4, .11), (77, 10.6, .15), (74, 11.9, .11), (70, 13.1, .11), (69, 14.4, .12), (65, 15.9, .12), (62, 17.2, .11),
                     (81, br + .05, .15), (78, br + .75, .13), (86, br + 1.5, .14), (83, br + 2.2, .12), (79, br + 2.85, .11),
                     (74, pl + .75, .13), (78, pl + 1.5, .12), (81, pl + 2.4, .12), (78, pl + 3.3, .10), (74, pl + 4.1, .10)):
        music.add(bell(n), at, g, .25 * np.sin(n))
    # deep drum hits
    def drum(f=46):
        u = tt(1.6)
        return np.sin(2 * np.pi * (f * u + 55 * (1 - np.exp(-u * 22)) / 22)) * np.exp(-u * 3.8) + .12 * filt(noise(1.6, .5), "lowpass", 700) * np.exp(-u * 16)
    for at, g in ((KELP, .40), (KELP + 1.6, .28), (KELP + 3.2, .32), (DIVE + .2, .34),
                  (rise, .4), (rise + .5, .42), (rise + 1.0, .46), (rise + 1.33, .5), (rise + 1.58, .55), (br, 1.0), (br + 1.75, .55)):
        music.add(drum(), at, g * .62)
    # --- spaces: the sea is a huge dark hall, the air is open
    w = reverb(dry.b, 3.4, 3800, .03, .55)[:N]
    lp = np.stack([filt(w[:, c], "lowpass", 7500) for c in (0, 1)], 1)
    u2 = np.maximum(under, seg(t, [(0, 0), (DUR, 0)]))[:, None]
    muff = np.stack([filt(w[:, c], "lowpass", 500) for c in (0, 1)], 1)
    wet = lp * u2 + muff * (1 - u2) * .25
    a = reverb(air.b, 2.0, 7000, .05, .22)[:N]
    ag = (1 - under)[:, None]
    am = np.stack([filt(a[:, c], "lowpass", 420) for c in (0, 1)], 1)
    a = a * ag + am * (1 - ag) * .5 * (t > br - .1)[:, None]
    m = reverb(music.b, 3.0, 5000, .02, .45)[:N]
    out = sea.b + wet + a + m * seg(t, [(0, .42), (4.3, .50), (13.8, .55), (14.3, .38), (18.6, .42), (br - .1, .85), (br, 1.05), (pl - .1, .95), (pl + .1, .62), (DUR, .5)])[:, None]
    out = np.stack([filt(out[:, c], "highpass", 24) for c in (0, 1)], 1)
    # duck a breath of silence right before the surface breaks
    out *= seg(t, [(0, 1), (br - .16, 1), (br - .07, .12), (br - .03, .12), (br, 1), (DUR, 1)])[:, None]
    # glue: slow RMS compressor + soft limiter
    e = np.sqrt(np.maximum(filt((out ** 2).mean(1), "lowpass", 3, 1), 1e-9))
    out = out * (np.maximum(e, .16) / .16)[:, None] ** -.25
    # dramatic arc: intimate eye, hushed dive, full-scale breach
    out *= seg(t, [(0, .75), (4, .8), (4.6, .8), (10, .85), (11, .95), (14, .95), (14.4, .72), (18.6, .78), (br - .1, 1.0), (br, 1.45), (br + 3.9, 1.3), (pl + .3, 1.15), (DUR, .75)])[:, None]
    out *= .95 / np.percentile(np.abs(out), 99.9)
    out = np.tanh(out * 1.05)
    out /= np.abs(out).max()
    out *= (smooth(0, .35, t) * (1 - smooth(DUR - 1.4, DUR - .03, t)))[:, None]
    return out * .89                                       # -1 dBFS ceiling


if __name__ == "__main__":
    write(compose())
