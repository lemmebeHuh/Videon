"""Midrunners v2: faster, livelier cut. See BRIEF-midrunners-v2.md

  python render_v2.py vo [n ...]   # generate VO lines (all, or line numbers)
  python render_v2.py stills       # contact sheet with safe-zone overlay
  python render_v2.py preview      # 540x960 preview
  python render_v2.py render       # final 1080x1920
"""
import sys, os, math, wave, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw
from functools import lru_cache
from scipy import signal
import render as R
from render import (W, H, FPS, DK, LT, RED, SR, tile, mix, cl, ease, BK, words, syl,
                    segments, align_words, load_wav, impact, whoosh, tick, step, scribble,
                    riser, make_ir, process_vo, limiter, true_peak, smooth_env, filt, sos,
                    noise, tt, db)

VO_DIR, VOICE = os.environ.get('VO_DIR_V2', 'vo_v2'), 'Algieba'
STYLE = ("Bahasa Indonesia santai, energik, tempo cepat, seperti kreator TikTok yang semangat, "
         "tetap natural, nada rendah, bukan gaya announcer. Ucapkan 'Midrunners' dalam bahasa Inggris "
         "(mid-RAN-ners), 'pace' dalam bahasa Inggris (peis), dan 'run, walk, ride' dalam bahasa Inggris.")
LINES = [
    ('hook1', "Nggak sempat?"),
    ('hook2', "Lagi sibuk?"),
    ('kami', "Biar kami yang gerak."),
    ('rwr', "Mau lari, jalan, atau gowes?"),
    ('detail', "Atur jarak, pace, sama lokasinya."),
    ('req', "Kamu tinggal request,"),
    ('tim', "tim kami yang turun ke jalan."),
    ('logo', "Midrunners. Kamu request, kami gerak."),
    ('dm', "DM sekarang!"),
]
GAP = {'hook2': .08, 'kami': .08, 'rwr': .06, 'detail': .06, 'req': .06, 'tim': .02, 'logo': .1, 'dm': .06}
LEAD, TAIL, PAD = .12, 1.3, .03


def vo_path(i, k): return f'{VO_DIR}/{i + 1:02d}_{k}.wav'


# ---------------------------------------------------------------- timeline
def load_lines():
    out, t = {}, LEAD
    for i, (k, txt) in enumerate(LINES):
        if i: t += GAP.get(k, 0)
        p = vo_path(i, k)
        if os.path.exists(p):
            x, sr = load_wav(p); sg = segments(x, sr)
            a, b = max(0, sg[0][0] - PAD), min(len(x) / sr, sg[-1][1] + PAD)
            x = x[int(a * sr):int(b * sr)]
            cues = align_words(txt, [(s - a, e - a) for s, e in sg])
            dur, audio = len(x) / sr, (x, sr)
        else:  # placeholder until VO exists (~6.5 syllables/s)
            ws = words(txt)
            dur = sum(syl(w) for w in ws) / 6.5 + .15 * sum(w[-1] in ',.?!' for w in ws[:-1])
            cues, audio = [f * dur for f in R.word_fracs(txt)], None
        out[k] = dict(t0=t, t1=t + dur, cw=[t + c for c in cues], audio=audio)
        t += dur
    return out, round((t + TAIL) * FPS) / FPS


L, DUR = load_lines()
HAVE_VO = any(v['audio'] for v in L.values())
MISSING = [k for k, v in L.items() if not v['audio']]
def cw(k, i): return L[k]['cw'][i]
def t0(k): return L[k]['t0']


# ---------------------------------------------------------------- drawing helpers
BG = {'R': R.base(RED, LT), 'D': R.BD, 'L': R.BL,
      'Rn': R.base(RED, LT, False), 'Dn': R.BE, 'Ln': R.base(LT, DK, False)}


def back(x, s=2.2):
    x = cl(x) - 1; return 1 + (s + 1) * x ** 3 + s * x ** 2


def eio(x): x = cl(x); return x * x * (3 - 2 * x)


@lru_cache(None)
def fit(s, size, w, maxw):
    while tile(s, size, (0, 0, 0), w).width - 12 > maxw: size -= 4
    return size


def rise(im, x, y, s, size, col, t, w='Bold', align='l', dur=.22):
    """masked slide-up, faster than v1"""
    if t <= 0: return
    tl = tile(s, size, col, w); dy = int(round((1 - ease(t / dur)) * tl.height))
    if dy >= tl.height: return
    if align == 'c': x -= tl.width // 2
    elif align == 'r': x -= tl.width
    c = tl.crop((0, 0, tl.width, tl.height - dy)); im.paste(c, (int(x) - 4, int(y) + dy), c)


def pop(im, x, y, s, size, col, t, w='Bold', align='l', dur=.24):
    """scale-in with overshoot, anchored on the aligned edge"""
    if t <= 0: return
    base = tile(s, size, col, w); k = .55 + .45 * back(t / dur); tl = base
    if abs(k - 1) > .003:
        tl = base.resize((max(1, int(base.width * k)), max(1, int(base.height * k))), Image.BILINEAR)
    px = x if align == 'l' else x - tl.width / 2 if align == 'c' else x - tl.width
    py = y + base.height / 2 - tl.height / 2
    a = cl(t / .07)
    m = tl.getchannel('A').point(lambda v: int(v * a)) if a < 1 else tl
    im.paste(tl, (int(px) - 4, int(py)), m)


def poly(a, pts, col, width, closed=False):
    cv2.polylines(a, [np.round(np.asarray(pts, float) * 16).astype(np.int32)], closed, col, width, cv2.LINE_AA, 4)


def circ(a, c, r, col, th=-1):
    cv2.circle(a, (int(c[0] * 16), int(c[1] * 16)), max(1, int(r * 16)), col, th, cv2.LINE_AA, 4)


def partial(p, prog):
    p = np.asarray(p, float); Lc = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    end = Lc[-1] * cl(prog)
    if end <= 0: return None
    q = p[Lc <= end]; ex = [np.interp(end, Lc, p[:, 0]), np.interp(end, Lc, p[:, 1])]
    return np.vstack([q, ex])


def spline(P, n=24):
    P = np.asarray(P, float); P = np.vstack([P[0], P, P[-1]]); out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for s in np.linspace(0, 1, n, endpoint=False):
            out.append(.5 * (2 * p1 + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s * s + (-p0 + 3 * p1 - 3 * p2 + p3) * s ** 3))
    out.append(P[-2]); return np.array(out)


def bike(a, ox, oy, sc, col, spin, width=8):
    T = lambda x, y: (ox + (x - 150) * sc, oy + (y - 930) * sc)
    for pts, _, _ in BK: poly(a, [T(x, y) for x, y in pts], col, width)
    for cx in (265, 635):  # spokes
        c = T(cx, 1150); r = 112 * sc
        for k in range(3):
            ang = spin + k * math.pi / 3
            poly(a, [(c[0] - r * math.cos(ang), c[1] - r * math.sin(ang)), (c[0] + r * math.cos(ang), c[1] + r * math.sin(ang))], col, 3)
        circ(a, c, 7, col)


# ---------------------------------------------------------------- scenes (absolute t)
def A1(t):
    im = BG['R'].copy()
    pop(im, 120, 430, 'Nggak', 210, LT, t - cw('hook1', 0) + .04)
    pop(im, 120, 640, 'sempat?', fit('sempat?', 210, 'Bold', 820), DK, t - cw('hook1', 1) + .04)
    return im


def A2(t):
    st = t0('hook2') - .02
    a = np.array(BG['D']); c, r = (250, 1115), 115
    circ(a, c, r, mix(DK, LT, .25), 6)
    for k in range(12):
        ang = k * math.pi / 6
        poly(a, [(c[0] + (r - 22) * math.cos(ang), c[1] + (r - 22) * math.sin(ang)), (c[0] + (r - 8) * math.cos(ang), c[1] + (r - 8) * math.sin(ang))], mix(DK, LT, .45), 4)
    sweep = (t - st) * 600
    if sweep > 0:
        arc = [(c[0] + r * math.cos(math.radians(-90 + sweep * i / 40)), c[1] + r * math.sin(math.radians(-90 + sweep * i / 40))) for i in range(41)]
        poly(a, arc, RED, 10)
    ang = math.radians(-90 + sweep)
    poly(a, [c, (c[0] + (r - 30) * math.cos(ang), c[1] + (r - 30) * math.sin(ang))], RED, 7)
    circ(a, c, 12, RED); poly(a, [(c[0] - 24, c[1] - r - 26), (c[0] + 24, c[1] - r - 26)], mix(DK, LT, .45), 12)
    im = Image.fromarray(a)
    pop(im, 120, 430, 'Lagi', 210, LT, t - cw('hook2', 0) + .04)
    pop(im, 120, 640, 'sibuk?', fit('sibuk?', 210, 'Bold', 820), RED, t - cw('hook2', 1) + .04)
    return im


SPEED = [(1010 + 37 * i % 240, 140 + 53 * i % 200, (i * 263) % 900) for i in range(9)]


def B(t):
    st = t0('kami') - .02; a = np.array(BG['L'])
    sc = .8; bx = 120 - 950 * (1 - ease((t - st - .02) / .45)); by = 965 + 2 * math.sin(t * 40)
    for y, ln, off in SPEED:  # streaks trailing the bike
        x = bx + 60 - ((off + (t - st) * 2200) % 900)
        if x + ln > bx + 40: continue
        poly(a, [(x, y), (x + ln, y)], mix(LT, DK, .35), 4)
    bike(a, bx, by, sc, DK, -(t - st) * 16)
    im = Image.fromarray(a)
    rise(im, 120, 420, 'Biar kami', 150, DK, t - cw('kami', 0) + .04)
    rise(im, 120, 590, 'yang gerak.', fit('yang gerak.', 150, 'Bold', 820), RED, t - cw('kami', 2) + .04)
    return im


def C_cuts(): return [t0('rwr') - .02, cw('rwr', 2) - .03, cw('rwr', 4) - .03]  # Mau lari, | jalan, | atau gowes?


def C(t):
    cuts = C_cuts(); i = sum(t >= c for c in cuts[1:])
    word, key, col, bar = [('Run.', 'Rn', LT, DK), ('Walk.', 'Dn', LT, RED), ('Ride.', 'Ln', DK, RED)][i]
    bgc = {'Rn': RED, 'Dn': DK, 'Ln': LT}[key]; lt = t - cuts[i]
    a = np.array(BG[key])
    w = 660 * ease((lt - .05) / .3)
    if w > 1: poly(a, [(120, 975), (120 + w, 975)], bar, 14)
    im = Image.fromarray(a)
    wt = t - cw('rwr', 1) + .04 if i == 0 else lt + .04  # 'Run.' lands on 'lari'
    pop(im, 120, 560, word, fit(word, 290, 'Bold', 820), col, wt, dur=.2)
    rise(im, 120, 1010, f'0{i + 1} / 03', 44, mix(bgc, col, .6), lt - .08, 'Medium')
    return im


ROUTE = spline([(150, 650), (250, 655), (310, 570), (430, 560), (480, 460), (610, 440), (670, 530), (790, 515), (850, 400), (905, 380)])


def D(t):
    st = t0('detail') - .02; a = np.array(BG['D'])
    poly(a, ROUTE, mix(DK, LT, .16), 6)
    q = partial(ROUTE, eio((t - st - .05) / max(.6, t0('req') - st - .25)))
    circ(a, ROUTE[0], 10, LT)
    if q is not None:
        poly(a, q, RED, 10); h = q[-1]
        ph = ((t - st) * 2.2) % 1
        circ(a, h, 16 + 26 * ph, mix(RED, DK, ph), 3); circ(a, h, 13, RED)
    rows = [('Jarak', cw('detail', 1)), ('Pace', cw('detail', 2)), ('Lokasi', cw('detail', 4))]
    for i, (_, s) in enumerate(rows):
        y = 790 + i * 130; w = 660 * ease((t - s + .04) / .3)
        if w > 1: poly(a, [(120, y + 115), (120 + w, y + 115)], mix(DK, LT, .18), 2)
    im = Image.fromarray(a); g = mix(DK, LT, .55)
    km = int(round(10 * ease((t - rows[0][1]) / .45)))
    sec = int(round(540 - 150 * ease((t - rows[1][1]) / .45)))
    vals = [f'{km} km', f'{sec // 60}:{sec % 60:02d} /km', 'Areamu']
    for i, ((k, s), v) in enumerate(zip(rows, vals)):
        y = 790 + i * 130
        rise(im, 120, y + 30, k, 40, g, t - s + .04, 'Medium')
        pop(im, 780, y + 12, v, 80, LT, t - s + .04, 'SemiBold', align='r')
    rise(im, 120, 1190, 'contoh', 30, g, t - st - .3, 'Medium')
    return im


def E(t):
    a = np.array(BG['L']); y = 740; tr = mix(LT, DK, .12)
    poly(a, [(120, y), (960, y)], tr, 12)
    p = .5 * ease((t - cw('req', 2) + .3) / .3) + .5 * ease((t - cw('tim', 3) + .3) / .3)
    if p > 0: poly(a, [(120, y), (120 + 840 * p, y)], RED, 12)
    for i, x in enumerate((120, 540, 960)):
        on_t = [t0('req'), cw('req', 2), cw('tim', 3)][i]
        on = t >= on_t
        circ(a, (x, y), 20, RED if on else tr)
        if on and t - on_t < .5:
            k = (t - on_t) / .5; circ(a, (x, y), 20 + 40 * ease(k), mix(RED, LT, k), 3)
    hx = 120 + 840 * p; circ(a, (hx, y - 34 - 10 * abs(math.sin(t * 14))), 11, DK)
    im = Image.fromarray(a)
    for i, (s, al, x) in enumerate([('Request', 'l', 120), ('Confirm', 'c', 540), ('Gas', 'r', 960)]):
        rise(im, x, 775, s, 40, DK if p >= i / 2 - 1e-3 else mix(LT, DK, .45), 9, 'SemiBold', al)
    if t < cw('tim', 0) - .04:
        rise(im, 120, 380, 'Kamu tinggal', 120, DK, t - cw('req', 0) + .04)
        rise(im, 120, 525, 'request,', 120, RED, t - cw('req', 2) + .04)
    else:
        rise(im, 120, 380, 'Tim kami', 120, DK, t - cw('tim', 0) + .04)
        rise(im, 120, 525, 'turun ke jalan.', fit('turun ke jalan.', 120, 'Bold', 820), RED, t - cw('tim', 3) + .04)
    pop(im, 120, 880, 'Gas.', 260, RED, t - cw('tim', 3) + .04)
    return im


def Fs(t):
    tl = cw('logo', 0) - .06; im = BG['Dn'].copy()
    if t > tl:
        lg = tile('midrunners.', 150, LT, 'SemiBold'); s = 1 + .6 * (1 - ease((t - tl) / .18))
        l = lg.resize((int(lg.width * s), int(lg.height * s)), Image.BILINEAR) if s > 1.002 else lg
        al = l.getchannel('A').point(lambda v: int(v * cl((t - tl) / .06)))
        im.paste(l, (540 - l.width // 2, 560 - l.height // 2), al)
    a = np.array(im)
    if t > tl + .12:
        w = 110 * ease((t - tl - .12) / .3); poly(a, [(540 - w, 670), (540 + w, 670)], RED, 9)
    td = cw('dm', 0) - .08
    if t > td:  # ring burst
        k = cl((t - td) / .6)
        if k < 1: cv2.ellipse(a, (540 * 16, 1060 * 16), (int((230 + 160 * ease(k)) * 16), int((65 + 120 * ease(k)) * 16)), 0, 0, 360, mix(RED, DK, k), 3, cv2.LINE_AA, 4)
        s = .6 + .4 * back((t - td) / .25)
        if t > td + .35: s *= 1 + .035 * math.sin(2 * math.pi * 2.2 * (t - td - .35))
        bw, bh = 220 * s, 65 * s
        cv2.rectangle(a, (int(540 - bw + bh), int(1060 - bh)), (int(540 + bw - bh), int(1060 + bh)), RED, -1, cv2.LINE_AA)
        circ(a, (540 - bw + bh, 1060), bh, RED); circ(a, (540 + bw - bh, 1060), bh, RED)
    im = Image.fromarray(a)
    pop(im, 540, 715, 'Kamu request,', 76, LT, t - cw('logo', 1) + .04, 'SemiBold', 'c')
    pop(im, 540, 810, 'kami gerak.', 76, RED, t - cw('logo', 3) + .04, 'SemiBold', 'c')
    if t > td + .06:
        pop(im, 540, 1028, 'DM sekarang', 50, LT, t - td - .06, 'SemiBold', 'c', dur=.2)
    return im


def scene_list():
    return [(0, A1), (t0('hook2') - .02, A2), (t0('kami') - .02, B), (C_cuts()[0], C),
            (t0('detail') - .02, D), (t0('req') - .02, E), (t0('logo') - .02, Fs)]


SC = scene_list()
PUSH = [SC[2][0], SC[4][0], SC[5][0]]


def hits():
    h = [(cw('hook1', 0), .8, 0), (cw('hook1', 1), 1, 0), (SC[1][0], .6, 0), (cw('hook2', 1), .9, 0)]
    h += [(cw('rwr', 1), 1, 0)] + [(c, 1, 0) for c in C_cuts()[1:]]
    h += [(cw('detail', i), .35, 0) for i in (1, 2, 4)]
    h += [(cw('tim', 3), 1, .6), (cw('logo', 0) - .06, 1.6, 1), (cw('dm', 0) - .08, .7, 0)]
    return h


HITS = hits()


def raw(t):
    i = max(j for j in range(len(SC)) if SC[j][0] <= t + 1e-6)
    st = SC[i][0]; en = SC[i + 1][0] if i + 1 < len(SC) else DUR
    a = np.array(SC[i][1](t))
    z = sum(s * math.exp(-(t - h) * 16) for h, s, _ in HITS if 0 <= t - h < .4)
    sh = sum(s * k * math.exp(-(t - h) * 14) for h, s, k in HITS if 0 <= t - h < .4)
    sc = 1 + .05 * z + .025 * (t - st) / max(.1, en - st)
    dx, dy = 16 * sh * math.sin(t * 91), 16 * sh * math.cos(t * 73)
    M = np.float32([[sc, 0, (1 - sc) * W / 2 + dx], [0, sc, (1 - sc) * H / 2 + dy]])
    return cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


@lru_cache(8)
def frozen(t): return raw(t)


def frame(t):
    for c in PUSH:  # push transition with motion blur
        if c <= t < c + .14:
            u = eio((t - c) / .14); o = int(W * (1 - u))
            prev, new = frozen(round(c - 1 / FPS, 4)), raw(t)
            a = np.concatenate([prev[:, W - o:], new[:, :W - o]], axis=1)
            k = int(110 * math.sin(math.pi * u)) | 1
            if k > 1: a = cv2.blur(a, (k, 1))
            return a
    a = raw(t)
    tl = cw('logo', 0) - .06
    if 0 <= t - tl < .2:  # white flash on logo slam
        f = .45 * math.exp(-(t - tl) * 22); a = (a * (1 - f) + 255 * f).astype(np.uint8)
    return a


# ---------------------------------------------------------------- audio
def ambience(n):
    """thin street bed: low rumble + air, decorrelated L/R, slow movement"""
    out = np.zeros((n, 2)); d = n / SR; t = np.arange(n) / SR
    for c in range(2):
        br = np.cumsum(noise(d)); br = filt(br, 'highpass', 25, 2); br = filt(br, 'lowpass', 260, 2)
        br /= np.abs(br).max() + 1e-9
        air = filt(noise(d), 'bandpass', [500, 3500]); air /= np.abs(air).max() + 1e-9
        lfo = .7 + .3 * np.sin(2 * np.pi * (.13 + .04 * c) * t + c)
        out[:, c] = br * .8 + air * .25 * lfo
    return out


def audio(out='a_v2.wav'):
    import pyloudnorm as pyln
    n = int(SR * DUR); sfx = np.zeros((n, 2)); verb = np.zeros((n, 2)); rng = R.rng

    def add(at, x, g=1., pan=0., wet=.2):
        i = int(at * SR)
        if i < 0: x, i = x[-i:], 0
        j = min(n, i + len(x))
        if j <= i: return
        Lg, Rg = math.cos((pan + 1) * math.pi / 4), math.sin((pan + 1) * math.pi / 4)
        seg = x[:j - i] * g * math.sqrt(2)
        sfx[i:j, 0] += seg * Lg; sfx[i:j, 1] += seg * Rg
        verb[i:j, 0] += seg * Lg * wet; verb[i:j, 1] += seg * Rg * wet

    def swish(at, d=.22, g=.25, pan=0.): add(at - d * .7, whoosh(d, 1.2), g, pan, .1)

    def push(at, g=.5):
        x = whoosh(.34, 1.3); i = int((at - .24) * SR); j = min(n, i + len(x)); k = j - i
        ang = (np.linspace(.7, -.7, len(x))[:k] + 1) * math.pi / 4
        for ch, f in ((0, np.cos), (1, np.sin)):
            sfx[i:j, ch] += x[:k] * f(ang) * g * 1.4; verb[i:j, ch] += x[:k] * f(ang) * g * .25

    # bed + a couple of distant passes
    sfx += ambience(n) * .05
    for at, pn in ((1.6, -.5), (8.5, .5), (13.5, -.3)):
        if at < DUR - 2: add(at, filt(whoosh(2.4), 'lowpass', 1400), .18, pn, .3)

    # A hook
    for i in (0, 1):
        swish(cw('hook1', i), g=.3, pan=(-.2, .2)[i]); add(cw('hook1', i), impact(.6, 1.2), .55, wet=.25)
    a2 = SC[1][0]; add(a2, impact(.5, 1.35), .35, wet=.2)
    at = a2
    while at < SC[2][0] - .05: add(at, tick(), .16, pan=-.3); at += .085
    add(cw('hook2', 1), impact(.7, 1.1), .5, wet=.25)

    # B bike
    push(SC[2][0]); add(SC[2][0] + .05, whoosh(.6), .35, .4)
    at = SC[2][0] + .1
    while at < SC[3][0] - .05: add(at, tick(False)[:800], .06, pan=-.2, wet=.05); at += .045
    add(cw('kami', 2), impact(.5, 1.3), .35, wet=.2)

    # C run / walk / ride
    for i, c in enumerate([cw('rwr', 1)] + C_cuts()[1:]):
        swish(c, .2, .35, (-.3, 0, .3)[i]); add(c, impact(.7, 1.1 + .05 * i), .65, wet=.25); add(c, tick(), .2)

    # D details
    push(SC[4][0]); d0 = SC[4][0]
    add(d0 + .05, R.scribble(max(.5, SC[5][0] - d0 - .3)), .09, .2, .1)
    for i in (1, 2, 4):
        s = cw('detail', i); add(s, tick(), .3, .2); add(s, impact(.35, 1.4), .3, wet=.15)
    s1, prev = cw('detail', 1), 0
    for f in range(int(.5 * FPS)):
        tt_ = s1 + f / FPS; km = int(round(10 * ease((tt_ - s1) / .45)))
        if km != prev: add(tt_, tick(), .1, .35); prev = km
    s2, prev = cw('detail', 2), 540
    for f in range(int(.5 * FPS)):
        tt_ = s2 + f / FPS; sec = int(round(540 - 150 * ease((tt_ - s2) / .45)))
        if sec // 10 != prev // 10: add(tt_, tick(), .09, .35); prev = sec

    # E process
    push(SC[5][0])
    for s in (t0('req'), cw('req', 2)): add(s, tick(), .3); add(s, impact(.4, 1.3), .3, wet=.15)
    g0 = cw('tim', 3); add(g0, impact(.9, 1.0), .7, wet=.3)
    at, i = g0 + .12, 0
    while at < SC[6][0] - .1: add(at, step(), .55, (-.2, .2)[i % 2], .1); at += .19; i += 1
    rd = .7; add(SC[6][0] - rd, riser(rd), .3, wet=.3)

    # F CTA
    tl = cw('logo', 0) - .06; add(tl, impact(2.4, .85), 1.0, wet=.45); add(tl, tick(), .3)
    swish(cw('logo', 1), .2, .2, -.2); swish(cw('logo', 3), .2, .2, .2)
    td = cw('dm', 0) - .08; add(td, impact(.6, 1.3), .55, wet=.25); add(td, tick(), .35); add(td, whoosh(.5), .25, wet=.3)

    ir = make_ir(.9)
    sfx += np.stack([signal.fftconvolve(verb[:, c], ir[:, c])[:n] for c in range(2)], 1) * .5
    sfx = signal.sosfilt(sos('highpass', 28), sfx, axis=0)
    sfx = signal.sosfilt(sos('lowpass', 15000), sfx, axis=0)

    meter = pyln.Meter(SR); vo = np.zeros(n)
    if HAVE_VO:
        for k, v in L.items():
            if not v['audio']: continue
            y = process_vo(*v['audio']); i = int(v['t0'] * SR); j = min(n, i + len(y)); vo[i:j] += y[:j - i]
        lv = meter.integrated_loudness(np.stack([vo, vo], 1)); ls = meter.integrated_loudness(sfx)
        sfx *= db(lv + 2 - ls)  # SFX stem sits ~2 LU above the voice
        env = smooth_env(np.abs(vo), .02, .3); env = np.minimum(1, env / (env.max() * .25 + 1e-9))
        sfx *= db(-2 * env)[:, None]  # light duck only
        sfx *= db(lv + 2 - meter.integrated_loudness(sfx))  # re-trim after the duck
        print(f'stems: VO {lv:.1f} LUFS, SFX {meter.integrated_loudness(sfx):.1f} LUFS')
    mixd = sfx + vo[:, None]
    for _ in range(3):
        mixd = limiter(mixd * db(-14 - meter.integrated_loudness(mixd)))
    tp = true_peak(mixd)
    if tp > -1: mixd *= db(-1 - tp)
    hop = int(SR * .05); m = mixd[:len(mixd) // hop * hop].reshape(-1, hop, 2)
    quiet = 20 * np.log10(np.sqrt((m ** 2).mean((1, 2))) + 1e-12) < -45
    run = best = 0
    for q in quiet: run = run + 1 if q else 0; best = max(best, run)
    print(f'audio: {meter.integrated_loudness(mixd):.1f} LUFS, true peak {true_peak(mixd):.1f} dBTP, longest silence {best * .05:.2f}s')
    with wave.open(out, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(mixd, -1, 1) * 32767).astype(np.int16).tobytes())


# ---------------------------------------------------------------- outputs
def stills(path='stills_v2.jpg'):
    c = C_cuts()
    ts = [cw('hook1', 1) + .3, SC[2][0] - .05, SC[3][0] - .05, c[0] + .3, c[1] + .3, c[2] + .3,
          SC[5][0] - .1, cw('tim', 3) + .4, DUR - .1]
    s = Image.new('RGB', (300 * len(ts), 533))
    for i, t in enumerate(ts):
        im = R.safe_overlay(Image.fromarray(frame(t)))
        s.paste(im.resize((300, 533), Image.LANCZOS), (i * 300, 0))
    s.save(path, quality=90)


def encode(out, scale=1., crf=18):
    audio('a_v2.wav')
    w, h = int(W * scale) // 2 * 2, int(H * scale) // 2 * 2
    vf = ['-vf', f'scale={w}:{h}:flags=lanczos'] if scale != 1 else []
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                          '-i', 'a_v2.wav', *vf, '-c:v', 'libx264', '-preset', 'veryfast' if scale != 1 else 'slow', '-crf', str(crf),
                          '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', 'tmp_v2.mp4'], stdin=subprocess.PIPE)
    for i in range(int(round(DUR * FPS))): p.stdin.write(np.ascontiguousarray(frame(i / FPS)).tobytes())
    p.stdin.close(); assert p.wait() == 0
    os.replace('tmp_v2.mp4', out)


def thumbnail(path='thumbnail_v2.jpg'):
    """energetic cover: red full-bleed, bike with speed lines; key content inside
    the safe zone and TikTok's centred 3:4 profile crop"""
    a = np.array(BG['R'])
    bx = 295
    for y, ln, off in SPEED:
        x0 = 40 + off % 160; x1 = min(x0 + ln, bx + 20)
        if x1 > x0 + 40: poly(a, [(x0, y + 10), (x1, y + 10)], mix(RED, LT, .45), 5)
    bike(a, bx, 985, .8, LT, .4)
    im = Image.fromarray(a)
    rise(im, 120, 370, 'Nggak sempat?', fit('Nggak sempat?', 84, 'Bold', 820), LT, 9)
    for i, w_ in enumerate(['Biar kami', 'yang gerak.']):
        rise(im, 120, 500 + i * 175, w_, fit(w_, 170, 'Bold', 840), DK, 9)
    d = ImageDraw.Draw(im)
    d.line([(120, 1310), (780, 1310)], fill=mix(RED, LT, .5), width=2)
    rise(im, 120, 1340, 'Run · Walk · Ride by request', 40, LT, 9, 'Medium')
    im.save(path, quality=92)


def gen_vo(only):
    import vo
    for i, (k, txt) in enumerate(LINES):
        if only and i + 1 not in only: continue
        for attempt in range(3):
            try: vo.tts(txt, vo_path(i, k), VOICE, STYLE); break
            except Exception as e: print(f'{k} attempt {attempt + 1} failed: {str(e)[:150]}')
        else: sys.exit(f'{k} failed')


def report():
    print('VO missing (placeholder timing):', MISSING or 'none')
    for k, v in L.items(): print(f'{k:7} {v["t0"]:5.2f}-{v["t1"]:5.2f}')
    print(f'total {DUR:.2f}s')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'render'
    if mode == 'vo': gen_vo([int(a) for a in sys.argv[2:]]); sys.exit()
    report()
    if mode == 'stills': stills()
    elif mode == 'preview': encode('preview_v2.mp4', scale=.5, crf=23)
    elif mode == 'render': encode('midrunners-v2.mp4')
    elif mode == 'thumb': thumbnail()
