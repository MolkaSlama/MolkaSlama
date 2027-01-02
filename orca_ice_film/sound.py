"""The soundtrack of the ice film: a seal, penguins, groaning ice, a whale, a leap into the cold air and home again.
usage: python sound.py            -> build/soundtrack.wav (48 kHz stereo)"""
from synth import *
from synth import rng
import score

WHALE = T0["swim"] + 11.6                                  # the whale is below us
DIVES = [T0["swim"] + 2.35 + .27 * i for i in range(6)] + [T0["swim"] + 3.3 + .33 * i for i in range(7)]      # the penguins break the surface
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
    H = orca_call([(0, 520), (.35, 700), (.7, 640), (1, 470)], 1.7, harm=4, bright=.6, vib=3.5)        # long, low and calm: he is home
    # he calls, and his family answers from the right; after the leap they greet him
    sw_ = T0["swim"]
    for x, at, g, p in ((M, .55, .13, .1), (H, sw_ + 7.3, .09, 0), (M, sw_ + 8.7, .15, .7), (C, sw_ + 9.7, .13, .6), (B, sw_ + 10.5, .10, .8), (C, WHALE + 1.3, .08, .3),
                        (M, pl + 1.5, .14, .6), (C, pl + 2.5, .12, .4), (H, pl + 3.1, .13, -.1)):
        dry.add(x, at, g, p)
    # --- the seal: a long falling trill, like a signal from space
    d = 2.3; u_ = tt(d); k_ = u_ / d
    f_ = 2600 * (.16 ** k_) * (1 + .10 * np.sign(np.sin(2 * np.pi * np.cumsum(13 - 8 * k_) / SR)) * (1 - .4 * k_)); f_ = np.convolve(f_, np.ones(240) / 240, "same")
    dry.add(np.sin(2 * np.pi * np.cumsum(f_) / SR) * np.minimum(1, u_ / .2) * (1 - k_) ** .6, T0["swim"] + .55, .075, -.55)
    # --- penguins: each one plops in and fizzes past
    for i, at in enumerate(DIVES):
        p_ = .7 * np.sin(i * 2.1)
        dry.add(filt(splash(.8, .5), "lowpass", 1600), at, .15, p_ * .5); dry.add(bubbles(1.3, 150, 500, 3200), at + .05, .085)
        if i < 6:
            dry.add(whoosh(.9, 260, 1700, .5), at + 1.15, .17, np.linspace(p_ * .3, p_, len(whoosh(.9, 260, 1700, .5))))
    for i in range(9):                                                     # and as they swim round us
        dry.add(whoosh(.7, 300, 1300, .5), T0["swim"] + 6.2 + .62 * i, .055 * rng.uniform(.7, 1.1), .8 * np.sin(i * 1.9))
        dry.add(whoosh(.7, 300, 1300, .5), pl + 1.0 + .42 * i, .050, .8 * np.sin(i * 2.3))
    # --- the ice itself: groans, and cracks that ring away like a whip
    for at, f0, d, g, p in ((1.2, 95, 2.2, .13, -.4), (T0["swim"] + 7.6, 70, 2.8, .20, -.6), (T0["swim"] + 10.0, 120, 1.6, .10, -.7), (pl + 2.2, 85, 2.2, .12, .3)):
        u_ = tt(d); k_ = u_ / d; f_ = f0 * (1 + .25 * np.sin(k_ * 5 + f0)); ph = 2 * np.pi * np.cumsum(f_) / SR
        st_ = sum(np.sin(ph * h + 2.2 * np.sin(ph * .251)) / h for h in (1, 2, 3, 5)) * (.6 + .4 * np.sin(2 * np.pi * 7.3 * u_ + 2 * np.sin(9 * u_)))
        dry.add(st_ * np.sin(np.pi * k_) ** 1.5 * .5, at, g, p)
    for at, g, p in ((3.1, .05, .5), (T0["swim"] + 1.9, .045, .7), (T0["swim"] + 6.9, .075, -.7), (T0["swim"] + 8.7, .060, -.5), (T0["swim"] + 9.3, .045, -.8), (pl + 3.1, .045, .5)):
        u_ = tt(.9); f_ = 350 + 5200 * np.exp(-u_ * 17)
        dry.add((np.sin(2 * np.pi * np.cumsum(f_) / SR) * np.exp(-u_ * 7) + .5 * filt(rng.normal(size=len(u_)), "highpass", 2500) * np.exp(-u_ * 160)) * np.minimum(1, u_ / .001), at, g, p)
    # --- the whale sings, very low, and we feel it
    for pts, d, at, g in (([(0, 82), (.3, 130), (.6, 118), (1, 64)], 2.6, WHALE - 2.0, .20), ([(0, 150), (.4, 240), (.7, 330), (1, 210)], 1.7, WHALE + .55, .13)):
        dry.add(orca_call(pts, d, harm=10, bright=.7, vib=3), at, g, -.1)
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
    # the penguins trumpet, near and far, and two of them land on the ice
    for at, f, d, g, p in ((.70, 430, .55, .085, .45), (1.22, 510, .42, .055, .6), (1.75, 390, .62, .075, .2), (2.40, 470, .50, .060, .5), (2.85, 420, .60, .050, -.3), (1.0, 560, .35, .030, -.6)):
        u_ = tt(d); b_ = orca_call([(0, f), (.3, f * 1.16), (1, f * .86)], d, harm=16, bright=1.5, vib=0)
        air.add(b_[:len(u_)] * (.45 + .55 * np.sign(np.sin(2 * np.pi * 15 * u_[:len(b_)] + f)) * .8) ** 2, br + at, g, p)
    for at in (1.05 + .70, 1.75 + .70):
        q_ = tt(.7); sl_ = filt(rng.normal(size=len(q_)), "bandpass", [700, 5200]) * np.exp(-q_ * 5); air.add(sl_ / np.abs(sl_).max(), br + at, .10, .1)
    # --- PLUNGE: slam shut into the muffled world
    st = tt(3.2)
    slam = np.sin(2 * np.pi * (30 * st + 48 * (1 - np.exp(-st * 7)) / 7)) * np.exp(-st * 1.9) * np.minimum(1, st / .004)
    dry.add(slam, pl - .04, .95)
    dry.add(filt(splash(2.2, 0), "lowpass", 900), pl - .04, .75)
    dry.add(bubbles(2.6, 230, 180, 1900), pl, .52)
    # --- music: see score.py
    music.b += score.music(br, pl)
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
    mg = seg(t, [(0, 1.0), (4.3, .95), (5.6, 1.25), (12.5, 1.25), (14.5, 1.05), (18.6, .82), (br - .1, .90), (br, 1.10), (pl - .1, 1.05), (pl + .1, .90), (pl + 2.5, 1.2), (DUR, 1.5)])[:, None]
    if os.environ.get("STEMS"):
        q = lambda v: np.round([v[i * SR:(i + 1) * SR].std() for i in range(int(DUR))], 3).tolist()
        print("effects", q(sea.b + wet + a)); print("music  ", q(m * mg))
    out = sea.b + wet + a + m * mg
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
    out *= (smooth(0, .35, t) * (1 - smooth(DUR - 1.0, DUR - .03, t)))[:, None]
    return out * .82


if __name__ == "__main__":
    write(compose())
