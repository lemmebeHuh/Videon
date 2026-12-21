import sys, subprocess, math, wave, re, os
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache
from scipy import signal
from scipy.ndimage import maximum_filter1d

W, H, FPS = 1080, 1920, 30
TARGET_DUR = 30.0
DK = (10, 10, 10); LT = (241, 241, 239); RED = (232, 61, 45)
D = os.environ.get('FONT_DIR', 'fonts') + '/'
VO_DIR = 'vo'

# ---------------------------------------------------------------- timeline
# VO per scene. Animation cues are tied to word indexes in these lines.
VO_TEXT = {
    1: "Ada aktivitas yang pengin jalan, tapi kamu nggak sempat?",
    2: "Lari, jalan, atau gowes? Tinggal pilih.",
    3: "Mau berapa kilo, pace berapa, di daerah mana, bilang aja.",
    4: "Begitu udah deal, tim kami yang turun ke jalan.",
    5: "Midrunners. Kamu yang request, kami yang gerak. DM aja, ya.",
}
BASE_LEN = [4, 4, 7, 7, 8]          # storyboard lengths, used to share leftover time
MIN_LEN = [3.6, 3.6, 5.6, 5.2, 5.2]  # what the animation itself needs
VO_IN, VO_TAIL = .3, .5


def words(s): return re.findall(r"[\w'-]+[.,?!]*", s)


def syl(w):
    w = re.sub(r'[^\w]', '', w)
    g = re.findall(r'[aiueoAIUEO]+', w)
    return len(g) if g else len(w)


def word_fracs(s):
    """rough position (0..1) of each word's start inside the spoken line"""
    ws = words(s); wt = []
    for w in ws:
        p = 1.6 if w[-1] in ',' else 2.6 if w[-1] in '.?!' else 0
        wt.append((syl(w), p))
    tot = sum(a + b for a, b in wt) - wt[-1][1]
    acc, out = 0, []
    for a, b in wt:
        out.append(acc / tot); acc += a + b
    return out


def load_wav(p):
    with wave.open(p) as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        x = np.frombuffer(w.readframes(n), np.int16).astype(float) / 32768
    if ch > 1: x = x.reshape(-1, ch).mean(1)
    return x, sr


def segments(x, sr, gap=.06, min_len=.06):
    """voiced stretches separated by pauses >= gap seconds"""
    hop = int(sr * .01); n = len(x) // hop
    rms = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
    v = rms > rms.max() * 10 ** (-32 / 20)
    segs, st, last, g = [], None, 0, 0
    for i in range(n):
        if v[i]:
            if st is None: st = i
            elif g >= gap * 100: segs.append((st, last + 1)); st = i
            last, g = i, 0
        else: g += 1
    segs.append((st, last + 1))
    return [(a * .01, b * .01) for a, b in segs if (b - a) * .01 >= min_len]


def align_words(text, segs):
    """word start times: phrase starts (after , . ?) pinned to pauses via a
    monotonic DP, words inside a phrase spread by syllables"""
    ws = words(text); fr = word_fracs(text)
    a, b = segs[0][0], segs[-1][1]
    ph = [0] + [i + 1 for i, w in enumerate(ws[:-1]) if w[-1] in ',.?!' and sum(syl(x) for x in ws[i + 1:]) > 1]
    est = [a + fr[i] * (b - a) for i in ph]
    S = [s for s, _ in segs]; P, N, SKIP = len(ph), len(S), .8

    @lru_cache(None)
    def solve(j, lo):  # best (cost, matches) for phrases j.. using segments >= lo
        if j == P: return 0., ()
        c, m = solve(j + 1, lo); opts = [(c + SKIP, (None,) + m)]
        for i in range(lo, N):
            c, m = solve(j + 1, i + 1); opts.append((c + abs(S[i] - est[j]), (i,) + m))
        return min(opts, key=lambda o: o[0])
    match = (0,) + solve(1, 1)[1]
    starts = [S[m] if m is not None else e for m, e in zip(match, est)]
    out = [0.] * len(ws)
    for p in range(P):
        w0, w1 = ph[p], ph[p + 1] if p + 1 < P else len(ws)
        t0 = starts[p]
        nxt = starts[p + 1] if p + 1 < P else b + 1
        t1 = max([e for s_, e in segs if s_ < nxt - 1e-6 and e > t0] or [t0 + .3])
        sy = [syl(w) for w in ws[w0:w1]]; tot = sum(sy); acc = 0
        for k, w in enumerate(range(w0, w1)):
            out[w] = t0 + (t1 - t0) * acc / tot; acc += sy[k]
    return out


def build_timeline():
    vo, cues, lens = {}, {}, []
    for k in range(1, 6):
        fr = word_fracs(VO_TEXT[k]); p = f'{VO_DIR}/scene{k}.wav'
        if os.path.exists(p):
            x, sr = load_wav(p); vo[k] = (x, sr)
            dur = len(x) / sr
            ts = align_words(VO_TEXT[k], segments(x, sr))
        else:  # placeholder estimate (~5 syllables/s) until VO exists
            ws = words(VO_TEXT[k])
            dur = sum(syl(w) for w in ws) / 5.0 + .25 * sum(w[-1] in ',.?!' for w in ws[:-1])
            ts = [f * dur for f in fr]
        cues[k] = [VO_IN + t for t in ts]
        lens.append((max(MIN_LEN[k - 1], VO_IN + dur + VO_TAIL), dur))
    need = [l for l, _ in lens]
    slack = TARGET_DUR - sum(need)
    if slack > 0:
        room = [max(0, b - n) for b, n in zip(BASE_LEN, need)]
        room[-1] += 1  # CTA always gets a share of the hold
        tot = sum(room)
        need = [n + slack * r / tot for n, r in zip(need, room)]
    need = [round(n * FPS) / FPS for n in need]
    starts = list(np.r_[0, np.cumsum(need)[:-1]])
    return starts, need, cues, vo, [d for _, d in lens]


ST, LEN, CUE, VO, VODUR = build_timeline()
DUR = sum(LEN)


def C(k, i): return CUE[k][i]


# ---------------------------------------------------------------- drawing
@lru_cache(None)
def F(s, w='SemiBold'): return ImageFont.truetype(D + ('InterDisplay-' if s >= 50 else 'Inter-') + w + '.otf', s)
def mix(a, b, t): return tuple(int(x + (y - x) * t) for x, y in zip(a, b))
def cl(x): return max(0., min(1., x))
def ease(x): return 1 - (1 - cl(x)) ** 4


@lru_cache(4000)
def tile(s, size, col, w):
    f = F(size, w); a, d = f.getmetrics()
    im = Image.new('RGBA', (int(f.getlength(s)) + 12, a + d + 4), col + (0,))
    ImageDraw.Draw(im).text((4, 0), s, font=f, fill=col + (255,))
    return im


def text(img, x, y, s, size, col, t=9, w='SemiBold', align='l'):
    """masked slide-up reveal; t = seconds since entry"""
    if t <= 0: return
    im = tile(s, size, col, w); dy = int(round((1 - ease(t / .45)) * im.height))
    if align == 'c': x -= im.width // 2
    if align == 'r': x -= im.width
    if dy >= im.height: return
    c = im.crop((0, 0, im.width, im.height - dy))
    img.paste(c, (int(x) - 4, int(y) + dy), c)


def base(bg, fg, header=True):
    im = Image.new('RGB', (W, H), bg); d = ImageDraw.Draw(im)
    g = mix(bg, fg, .045)
    for x in range(0, W, 135): d.line([(x, 0), (x, H)], fill=g, width=2)
    for y in range(0, H, 135): d.line([(0, y), (W, y)], fill=g, width=2)
    if header:
        text(im, 120, 248, 'midrunners.', 34, fg)
        text(im, 960, 252, 'Run · Walk · Ride', 28, mix(bg, fg, .55), w='Medium', align='r')
    return im


BD = base(DK, LT); BL = base(LT, DK); BE = base(DK, LT, False)


def draw_path(im, pts, prog, col, width):
    a = np.array(im)
    p = np.array(pts, float); L = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    end = L[-1] * cl(prog)
    if end <= 0: return im
    q = p[L <= end]
    ex = [np.interp(end, L, p[:, 0]), np.interp(end, L, p[:, 1])]
    q = np.vstack([q, ex])
    cv2.polylines(a, [np.round(q * 16).astype(np.int32)], False, col, width, cv2.LINE_AA, 4)
    return Image.fromarray(a)


def dot(im, x, y, r, col, th=-1):
    a = np.array(im); cv2.circle(a, (int(x * 16), int(y * 16)), int(r * 16), col, th, cv2.LINE_AA, 4); return Image.fromarray(a)


def arc(cx, cy, r, a0=180, turn=360, n=90):
    return [(cx + r * math.cos(math.radians(a0 + turn * i / n)), cy + r * math.sin(math.radians(a0 + turn * i / n))) for i in range(n + 1)]


# bike drawn as separate strokes: (points, start, duration)
BK = [([(150, 1150)] + arc(265, 1150, 115), .0, 1.0),
      (arc(635, 1150, 115), .5, 1.0),
      ([(265, 1150), (390, 990), (570, 990), (440, 1150), (265, 1150)], 1.0, .7),
      ([(440, 1150), (365, 950), (325, 950), (410, 950)], 1.5, .5),
      ([(635, 1150), (555, 940), (620, 930), (645, 960)], 1.7, .5)]
BIKE_T0 = 1.2


def s1(t):
    im = BD.copy()
    text(im, 120, 420, 'Gimana kalau', 96, LT, t - .15)
    text(im, 120, 530, 'request-mu', 96, LT, t - .6)
    text(im, 120, 640, 'bisa gerak?', 96, RED, t - 1.4)
    for pts, st, du in BK: im = draw_path(im, [(x, y - 60) for x, y in pts], ease((t - BIKE_T0 - st * .8) / du), RED, 9)
    return im


def s2_starts(): return [C(2, 0) - .05, C(2, 1) - .05, C(2, 3) - .05, C(2, 4) - .05]


def s2(t):
    im = BL.copy(); starts = s2_starts()
    for i, s in enumerate(['Run.', 'Walk.', 'Ride.']):
        later = i < 2 and t >= starts[i + 1]
        text(im, 120, 430 + i * 225, s, 210, mix(LT, DK, .35) if later else DK, t - starts[i], 'Bold')
    text(im, 120, 1160, 'Tinggal pilih.', 60, RED, t - starts[3])
    return im


def s3_rows(): return [max(.25, C(3, 0) - .2), C(3, 1) - .05, C(3, 3) - .05, C(3, 5) - .05]
def s3_end(): return C(3, 8) - .05


def s3(t):
    im = BD.copy(); d = ImageDraw.Draw(im); g = mix(DK, LT, .55)
    text(im, 120, 370, 'Detail request', 34, LT, t - .05)
    d.line([(120, 426), (120 + 660 * ease(t / .6), 426)], fill=LT, width=2)
    r = s3_rows()
    km = int(round(10 * ease((t - r[1] - .1) / .8)))
    sec = int(round(480 - 90 * ease((t - r[2] - .1) / .8)))
    rows = [('Aktivitas', 'Run'), ('Jarak', f'{km} km'), ('Pace', f'{sec // 60}:{sec % 60:02d} /km'), ('Lokasi', 'Areamu')]
    for i, ((k, v), st) in enumerate(zip(rows, r)):
        y = 465 + i * 140
        text(im, 120, y + 32, k, 38, g, t - st, 'Medium')
        text(im, 780, y + 8, v, 70, LT, t - st - .08, align='r')
        if t > st: d.line([(120, y + 122), (120 + 660 * ease((t - st) / .5), y + 122)], fill=mix(DK, LT, .16), width=2)
    e = s3_end()
    text(im, 120, 1010, 'Suka-suka', 104, LT, t - e)
    text(im, 120, 1115, 'kamu.', 104, RED, t - e - .2)
    text(im, 780, 375, 'contoh', 28, g, t - .3, 'Medium', 'r')
    return im


def s4_steps(): return [.3, C(4, 2) - .05, C(4, 3) - .05]


def s4(t):
    im = BL.copy(); g = mix(LT, DK, .55)
    text(im, 120, 370, 'Alurnya', 34, DK, t - .05)
    d = ImageDraw.Draw(im); d.line([(120, 426), (120 + 660 * ease(t / .6), 426)], fill=DK, width=2)
    st = s4_steps(); ys = [560, 820, 1080]
    im = draw_path(im, [(140, ys[0]), (140, ys[2])], 1, (205, 205, 203), 5)
    d1 = min(.7, st[1] - st[0] - .15); d2 = min(.7, st[2] - st[1] - .1)
    prog = .5 * ease((t - (st[1] - d1)) / d1) + .5 * ease((t - (st[2] - d2)) / d2)
    im = draw_path(im, [(140, ys[0]), (140, ys[2])], prog, RED, 7)
    for i, (a, b) in enumerate([('Request.', 'Kamu kirim detailnya'), ('Confirm.', 'Kita deal dulu'), ('Gas.', 'Tim kami turun ke jalan')]):
        on = t >= st[i]
        im = dot(im, 140, ys[i], 20, RED if on else (205, 205, 203))
        if on and t - st[i] < .7:
            k = (t - st[i]) / .7; im = dot(im, 140, ys[i], 20 + 34 * ease(k), mix(RED, LT, k), 3)
        text(im, 210, ys[i] - 72, a, 108, DK, t - st[i], 'Bold')
        text(im, 214, ys[i] + 58, b, 40, g, t - st[i] - .15, 'Medium')
    return im


LOGO_T = .15
def s5_cues(): return C(5, 1) - .05, C(5, 4) - .05, C(5, 7) - .2


def s5(t):
    im = BE.copy()
    lg = tile('midrunners.', 132, LT, 'SemiBold')
    k = ease((t - LOGO_T) / .5)
    if t > LOGO_T:
        s = 1.12 - .12 * k; l = lg.resize((int(lg.width * s), int(lg.height * s)), Image.LANCZOS)
        al = l.getchannel('A').point(lambda v: int(v * cl((t - LOGO_T) / .2)))
        im.paste(l, (540 - l.width // 2, 640 - l.height // 2), al)
    d = ImageDraw.Draw(im)
    if t > .6: d.line([(540 - 90 * ease((t - .6) / .5), 750), (540 + 90 * ease((t - .6) / .5), 750)], fill=RED, width=8)
    a, b, c = s5_cues()
    text(im, 540, 830, 'Kamu request,', 70, LT, t - a, align='c')
    text(im, 540, 920, 'kami gerak.', 70, mix(DK, LT, .55), t - b, align='c')
    if t > c:
        k = ease((t - c) / .5); y = 1110 + (1 - k) * 50
        d.rounded_rectangle([340, y, 740, y + 120], 60, fill=mix(DK, RED, k))
        text(im, 540, y + 32, 'DM kami', 46, mix(RED, LT, k), align='c')
    return im


SCENES = [s1, s2, s3, s4, s5]


def frame(t):
    i = max(j for j in range(5) if ST[j] <= t + 1e-6)
    return SCENES[i](t - ST[i])


# ---------------------------------------------------------------- audio
SR = 48000
rng = np.random.default_rng(7)


def tt(d): return np.arange(int(SR * d)) / SR
def sos(kind, f, order=2): return signal.butter(order, f, kind, fs=SR, output='sos')
def filt(x, kind, f, order=2): return signal.sosfilt(sos(kind, f, order), x)
def noise(d): return rng.standard_normal(int(SR * d))
def db(x): return 10 ** (x / 20)


def smooth_env(x, att, rel):
    """one-pole follower with separate attack/release (seconds)"""
    a, r = math.exp(-1 / (SR * att)), math.exp(-1 / (SR * rel))
    y = np.empty_like(x); v = 0.
    for i, s in enumerate(x):
        c = a if s > v else r
        v = c * v + (1 - c) * s; y[i] = v
    return y


def impact(d=1.4, pitch=1.):
    """felt sub hit: pitch-dropping body + soft noise thump + tiny transient"""
    t = tt(d); f0 = 48 * pitch * (1 + .9 * np.exp(-t * 18))
    body = np.sin(2 * np.pi * np.cumsum(f0) / SR) * np.exp(-t * 3.2)
    thump = filt(noise(d), 'lowpass', 180, 4) * np.exp(-t * 14) * 2.2
    n = int(SR * .012); tr = np.zeros_like(t)
    tr[:n] = filt(noise(.012), 'bandpass', [900, 6000]) * np.linspace(1, 0, n) ** 2 * .5
    x = np.tanh(1.6 * (body + thump + tr)) / np.tanh(1.6)
    return x * np.minimum(1, t * 600)


def whoosh(d=.55, bright=1.):
    """air movement: noise through a band that sweeps up, asymmetric swell"""
    t = tt(d); n = noise(d); u = t / d
    bands = [(250, 700), (600, 1600), (1400, 3600), (3000, 7500 * bright)]
    out = np.zeros_like(t)
    for i, b in enumerate(bands):
        w = np.exp(-((u * 3.2 - i) ** 2) / .9)
        out += filt(n, 'bandpass', b) * w
    env = np.where(u < .7, (u / .7) ** 2.2, ((1 - u) / .3) ** 1.5)
    return out * env


def tick(gain_jit=True):
    """soft tactile tick: short filtered noise + small damped resonance, varied each time"""
    d = .05; t = tt(d)
    f = rng.uniform(1700, 2300)
    n = filt(noise(d), 'bandpass', [f * .8, f * 2.2]) * np.exp(-t * rng.uniform(160, 220))
    body = np.sin(2 * np.pi * rng.uniform(520, 680) * t) * np.exp(-t * 90) * .35
    return (n * 1.4 + body) * (db(rng.uniform(-2, 1)) if gain_jit else 1)


def step():
    """footstep on asphalt: heel thud + gritty scuff, randomised"""
    d = .22; t = tt(d)
    thud = filt(noise(d), 'lowpass', rng.uniform(220, 320), 4) * np.exp(-t * 38) * 2.5
    sc = filt(noise(d), 'bandpass', [1200, 4500]) * np.exp(-((t - .02) ** 2) / .0004) * .35
    return (thud + sc) * db(rng.uniform(-2.5, 0))


def scribble(d):
    """marker drawing texture"""
    t = tt(d); n = filt(noise(d), 'bandpass', [1800, 6500])
    am = .6 + .4 * np.sin(2 * np.pi * 7 * t + rng.uniform(0, 6)) * np.sin(2 * np.pi * 2.3 * t)
    env = np.minimum(1, t * 8) * np.minimum(1, (d - t) * 6)
    return n * am * env


def riser(d):
    t = tt(d); u = t / d; out = np.zeros_like(t); n = noise(d)
    for i, b in enumerate([(400, 1200), (1000, 3000), (2500, 8000)]):
        out += filt(n, 'bandpass', b) * u ** (2 + i)
    return out * np.minimum(1, (d - t) * 30)


def make_ir(rt=1.0, d=1.3):
    t = tt(d); ir = np.zeros((len(t), 2))
    for c in range(2):
        x = filt(noise(d), 'lowpass', 5500) * np.exp(-t * 6.9 / rt)
        x[:int(SR * .012)] = 0; ir[:, c] = x
    return ir / np.sqrt((ir ** 2).sum() / 2)


def process_vo(x, sr):
    x = signal.resample_poly(x, SR, sr) if sr != SR else x
    x = filt(x, 'highpass', 85, 2)
    x = x / (np.abs(x).max() + 1e-9)
    # gentle presence lift around 3.5 kHz
    x = x + .25 * filt(x, 'bandpass', [2500, 5000])
    # 3:1 compressor, -20 dB threshold
    env = np.sqrt(smooth_env(x ** 2, .005, .12) + 1e-12)
    lv = 20 * np.log10(env); over = np.maximum(0, lv + 20)
    x = x * db(-over * (1 - 1 / 3))
    return x / (np.abs(x).max() + 1e-9) * db(-3)


def limiter(x, ceil_db=-1.2, look=.002, rel=.08):
    ceil = db(ceil_db); n = int(SR * look)
    pk = maximum_filter1d(np.abs(x).max(1), 2 * n + 1)
    g = np.minimum(1, ceil / (pk + 1e-12))
    g = 1 - smooth_env(1 - g, 1e-5, rel)
    return x * g[:, None]


def true_peak(x):
    return 20 * np.log10(np.abs(signal.resample_poly(x, 4, 1, axis=0)).max() + 1e-12)


def audio(out='a.wav', with_vo=True):
    import pyloudnorm as pyln
    n = int(SR * (DUR + .1)); sfx = np.zeros((n, 2)); verb = np.zeros((n, 2))

    def add(at, x, g=1., pan=0., wet=.2):
        i = int(at * SR); j = min(n, i + len(x))
        if j <= i: return
        L, R = math.cos((pan + 1) * math.pi / 4), math.sin((pan + 1) * math.pi / 4)
        seg = x[:j - i] * g * math.sqrt(2)
        sfx[i:j, 0] += seg * L; sfx[i:j, 1] += seg * R
        verb[i:j, 0] += seg * L * wet; verb[i:j, 1] += seg * R * wet

    def pan_whoosh(at, d=.55, g=.3, direction=1):
        x = whoosh(d); u = np.linspace(-.6, .6, len(x)) * direction
        i = int(at * SR); j = min(n, i + len(x)); k = j - i
        a = (u[:k] + 1) * math.pi / 4
        sfx[i:j, 0] += x[:k] * np.cos(a) * g * 1.4; sfx[i:j, 1] += x[:k] * np.sin(a) * g * 1.4
        verb[i:j, 0] += x[:k] * np.cos(a) * g * .3; verb[i:j, 1] += x[:k] * np.sin(a) * g * .3

    S = ST
    # scene transitions: whoosh peaking on each hard cut
    for k in range(1, 5): pan_whoosh(S[k] - .4, .55, .28, 1 if k % 2 else -1)

    # 1 hook
    add(S[0] + .02, impact(1.6), .55, wet=.35)
    for pts, st, du in BK:
        add(S[0] + BIKE_T0 + st * .8, scribble(du * .9), .05, pan=(pts[0][0] - 450) / 900, wet=.1)

    # 2 choices
    for i, st in enumerate(s2_starts()[:3]):
        add(S[1] + st, impact(.6, 1.25), .32, wet=.25)
        add(S[1] + st, tick(), .18, pan=(-.2, 0, .2)[i])
    add(S[1] + s2_starts()[3], tick(), .22)

    # 3 details: tick per row, ticks follow the counters, hit on "Suka-suka"
    r = s3_rows()
    for i, st in enumerate(r): add(S[2] + st, tick(), .25, pan=.15)
    prev = 0
    for f in range(int(.9 * FPS)):  # km counter steps
        tt_ = r[1] + .1 + f / FPS; km = int(round(10 * ease((tt_ - r[1] - .1) / .8)))
        if km != prev: add(S[2] + tt_, tick(), .09, pan=.3); prev = km
    prev = 480
    for f in range(int(.9 * FPS)):  # pace counter, tick each 10 s step
        tt_ = r[2] + .1 + f / FPS; sec = int(round(480 - 90 * ease((tt_ - r[2] - .1) / .8)))
        if sec // 10 != prev // 10: add(S[2] + tt_, tick(), .08, pan=.3); prev = sec
    add(S[2] + s3_end(), impact(1.2), .42, wet=.3)

    # 4 process: hit per dot, then footsteps and a freewheel tail on "Gas."
    for i, st in enumerate(s4_steps()):
        add(S[3] + st, impact(.7, 1.1), .3, wet=.25); add(S[3] + st, tick(), .16)
    g0 = S[3] + s4_steps()[2] + .35
    for i in range(6): add(g0 + i * .33 + rng.uniform(-.015, .015), step(), .5, pan=(-.15 if i % 2 else .15), wet=.12)
    at, gap = g0 + 2.1, .035
    while at < min(g0 + 3.4, S[4] - .5): add(at, tick(False)[:900], .05, pan=.25, wet=.05); at += gap; gap *= 1.08
    rd = .9; add(S[4] - rd, riser(rd), .12, wet=.3)

    # 5 CTA
    add(S[4] + LOGO_T, impact(2.6, .9), .85, wet=.45)
    add(S[4] + s5_cues()[2] + .05, tick(), .28)

    # room + bus EQ
    ir = make_ir()
    wet = np.stack([signal.fftconvolve(verb[:, c], ir[:, c])[:n] for c in range(2)], 1)
    sfx = sfx + wet * .5
    sfx = signal.sosfilt(sos('highpass', 28), sfx, axis=0)
    sfx = signal.sosfilt(sos('lowpass', 15000), sfx, axis=0)

    vo = np.zeros(n)
    if with_vo and VO:
        for k, (x, sr) in VO.items():
            y = process_vo(x, sr); i = int((S[k - 1] + VO_IN) * SR); j = min(n, i + len(y))
            vo[i:j] += y[:j - i]
        # duck SFX ~9 dB while VO speaks
        env = smooth_env(np.abs(vo), .02, .35)
        env = np.minimum(1, env / (env.max() * .25 + 1e-9))
        sfx *= db(-9 * env)[:, None]
        sfx *= db(-3)  # sit SFX under the voice (+3 dB vs first pass)
    mixd = sfx + vo[:, None] * .9
    mixd = mixd[:int(SR * DUR)]

    meter = pyln.Meter(SR)
    for _ in range(3):
        lu = meter.integrated_loudness(mixd)
        mixd = limiter(mixd * db(-14 - lu))
    tp = true_peak(mixd)
    if tp > -1: mixd *= db(-1 - tp)
    print(f'audio: {meter.integrated_loudness(mixd):.1f} LUFS, true peak {true_peak(mixd):.1f} dBTP')
    with wave.open(out, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(mixd, -1, 1) * 32767).astype(np.int16).tobytes())


# ---------------------------------------------------------------- outputs
def safe_overlay(im):
    d = ImageDraw.Draw(im)
    d.rectangle([120, 240, 960, 1260], outline=(0, 160, 255), width=3)
    d.line([(780, 840), (780, 1260)], fill=(0, 160, 255), width=3)
    return im


def stills(path='stills.jpg'):
    ts = [ST[i] + LEN[i] - .25 for i in range(5)]
    s = Image.new('RGB', (2700, 960))
    for i, t in enumerate(ts): s.paste(safe_overlay(frame(t)).resize((540, 960), Image.LANCZOS), (i * 540, 0))
    s.save(path, quality=90)


def encode(out, scale=1., crf=18, with_vo=True):
    audio('a.wav', with_vo)
    w, h = int(W * scale) // 2 * 2, int(H * scale) // 2 * 2
    vf = ['-vf', f'scale={w}:{h}:flags=lanczos'] if scale != 1 else []
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                          '-i', 'a.wav', *vf, '-c:v', 'libx264', '-preset', 'veryfast' if scale != 1 else 'slow', '-crf', str(crf),
                          '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', 'tmp.mp4'], stdin=subprocess.PIPE)
    for i in range(int(round(DUR * FPS))): p.stdin.write(frame(i / FPS).tobytes())
    p.stdin.close(); assert p.wait() == 0
    os.replace('tmp.mp4', out)


def thumbnail(path='thumbnail.jpg'):
    """TikTok cover, 1080x1920. Key content kept inside the safe zone and the
    centred 3:4 crop TikTok uses on the profile grid (y 240-1680)."""
    im = BD.copy()
    for i, (w_, c) in enumerate([('Kamu', LT), ('request,', LT), ('kami', RED), ('gerak.', RED)]):
        text(im, 120, 380 + i * 140 + (20 if i > 1 else 0), w_, 136, c, w='Bold')
    sc = .78  # smaller bike, fitted under the headline
    for pts, st, du in BK:
        im = draw_path(im, [(120 + (x - 150) * sc, 1000 + (y - 930) * sc) for x, y in pts], 1, LT, 8)
    d = ImageDraw.Draw(im)
    d.line([(120, 1310), (780, 1310)], fill=mix(DK, LT, .25), width=2)
    text(im, 120, 1340, 'Run · Walk · Ride by request', 40, mix(DK, LT, .6), w='Medium')
    im.save(path, quality=92)


def report():
    print('VO:', 'found' if VO else 'missing (placeholder timing)')
    for i in range(5):
        print(f'scene {i + 1}: start {ST[i]:5.2f}  len {LEN[i]:4.2f}  vo {VODUR[i]:4.2f}s')
    print(f'total {DUR:.2f}s')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'render'
    report()
    if mode == 'stills': stills()
    elif mode == 'thumb': thumbnail()
    elif mode == 'preview': encode('preview.mp4', scale=.5, crf=23)
    elif mode == 'render': encode('midrunners-motion-30s.mp4')
