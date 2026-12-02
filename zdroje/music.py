# Music-box arrangement of "Silent Night" (Franz X. Gruber, 1818 - public domain)
import numpy as np, sys, wave

SR = 44100
TOTAL = float(sys.argv[2])
OUT = sys.argv[1]

def hz(n):  # midi -> Hz
    return 440.0 * 2 ** ((n - 69) / 12)

C4 = 60
N = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
def m(name, octv=4):
    return 12 * (octv + 1) + N[name]

G4, A4, E4, D5, B4, C5, F5, E5, F4, D4, C4_ = m('G'), m('A'), m('E'), m('D', 5), m('B'), m('C', 5), m('F', 5), m('E', 5), m('F'), m('D'), m('C')
mel = [
    (G4, 1.5), (A4, .5), (G4, 1), (E4, 3), (G4, 1.5), (A4, .5), (G4, 1), (E4, 3),
    (D5, 2), (D5, 1), (B4, 3), (C5, 2), (C5, 1), (G4, 3),
    (A4, 2), (A4, 1), (C5, 1.5), (B4, .5), (A4, 1), (G4, 1.5), (A4, .5), (G4, 1), (E4, 3),
    (A4, 2), (A4, 1), (C5, 1.5), (B4, .5), (A4, 1), (G4, 1.5), (A4, .5), (G4, 1), (E4, 3),
    (D5, 2), (D5, 1), (F5, 1.5), (D5, .5), (B4, 1), (C5, 3), (E5, 3),
    (C5, 1), (G4, 1), (E4, 1), (G4, 1.5), (F4, .5), (D4, 1), (C4_, 6),
]
assert abs(sum(d for _, d in mel) - 72) < 1e-6
CH = {'C': [48, 55, 60, 64], 'F': [41, 53, 57, 60], 'G7': [43, 53, 55, 59]}
bars = ['C', 'C', 'C', 'C', 'G7', 'G7', 'C', 'C', 'F', 'F', 'C', 'C', 'F', 'F', 'C', 'C', 'G7', 'G7', 'C', 'C', 'C', 'G7', 'C', 'C']

# structure: 2 intro bars + verse + verse (with glockenspiel doubling) + 3 ending bars
BEATS = 6 + 72 + 72 + 9
BPM = BEATS / (TOTAL - 2.5) * 60
SPB = 60 / BPM
L = int(SR * (TOTAL + 0.5))
melbus = np.zeros(L); padbus = np.zeros(L); bellbus = np.zeros(L)

def musicbox(f, dur, vel):
    n = int(SR * min(dur + 2.5, 4.5)); t = np.arange(n) / SR
    env = np.exp(-t * 2.2) * np.minimum(1, t / 0.003)
    s = (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 3)
         + 0.18 * np.sin(2 * np.pi * 4.07 * f * t) * np.exp(-t * 7) + 0.08 * np.sin(2 * np.pi * 6.3 * f * t) * np.exp(-t * 12))
    return s * env * vel

def glock(f, vel):
    n = int(SR * 3); t = np.arange(n) / SR
    env = np.exp(-t * 2.8) * np.minimum(1, t / 0.002)
    return (np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * 2.76 * f * t) * np.exp(-t * 6)) * env * vel

def pad(f, dur, vel):
    n = int(SR * (dur + 1.2)); t = np.arange(n) / SR
    env = np.minimum(1, t / 0.6) * np.where(t > dur, np.exp(-(t - dur) * 4), 1)
    s = sum(np.sin(2 * np.pi * f * (1 + d) * t + p) for d, p in [(0, 0), (0.0025, 1), (-0.0025, 2)]) / 3
    s += 0.25 * np.sin(2 * np.pi * 2 * f * t)
    return s * env * vel

def jingle(vel):
    n = int(SR * 0.25); t = np.arange(n) / SR
    rng = np.random.default_rng(int(vel * 1e6) % 1000)
    noise = rng.standard_normal(n)
    noise = np.diff(np.concatenate([[0], noise]))  # high-pass-ish
    tone = sum(np.sin(2 * np.pi * fr * t) for fr in (5200, 6900, 8300)) / 3
    return (0.6 * noise + 0.5 * tone) * np.exp(-t * 28) * vel

def put(bus, sig, t0):
    i = int(t0 * SR)
    if i >= L: return
    e = min(L, i + len(sig)); bus[i:e] += sig[:e - i]

beat = 0.0
# intro: arpeggio on C
for k, nt in enumerate([60, 64, 67, 72, 67, 64]):
    put(melbus, musicbox(hz(nt + 12), SPB, 0.22), 2.0 + (beat + k) * SPB)
for b in range(2):
    for nt in CH['C']:
        put(padbus, pad(hz(nt), 3 * SPB, 0.07), 2.0 + (beat + 3 * b) * SPB)
beat += 6
for verse in range(2):
    vb = beat
    for nt, d in mel:
        tt = 2.0 + beat * SPB
        put(melbus, musicbox(hz(nt + 12), d * SPB, 0.30), tt)
        if verse == 1:
            put(melbus, glock(hz(nt + 24), 0.07), tt)
        beat += d
    for bi, cn in enumerate(bars):
        ch = CH[cn]
        tt = 2.0 + (vb + 3 * bi) * SPB
        for nt in ch:
            put(padbus, pad(hz(nt), 3 * SPB, 0.06 if verse == 0 else 0.075), tt)
        put(padbus, pad(hz(ch[0] - 12), 3 * SPB, 0.08), tt)
        # soft sleigh bells on beats 2 and 3
        for k in (1, 2):
            put(bellbus, jingle(0.05 if verse == 0 else 0.08), tt + k * SPB)
        # music-box harmony on beat 1 (broken chord)
        put(melbus, musicbox(hz(ch[1] + 12), SPB, 0.08), tt + 0.5 * SPB)
# ending
for nt in [72, 76, 79, 84]:
    put(melbus, musicbox(hz(nt + 12), 6 * SPB, 0.18), 2.0 + beat * SPB + (nt - 72) * 0.06)
for nt in CH['C'] + [36]:
    put(padbus, pad(hz(nt), 7 * SPB, 0.07), 2.0 + beat * SPB)

mix = melbus + padbus + bellbus * 0.8

def reverb(x, secs=2.8, wet=0.32):
    n = int(SR * secs); t = np.arange(n) / SR
    rng = np.random.default_rng(3)
    ir = rng.standard_normal(n) * np.exp(-t * 3.2 / secs * 2)
    ir[0] = 0
    ir /= np.sqrt((ir ** 2).sum())
    nfft = 1 << int(np.ceil(np.log2(len(x) + n)))
    y = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(ir, nfft), nfft)[:len(x)]
    return x * (1 - wet) + y * wet * 1.6

L_ = reverb(mix); R_ = reverb(np.roll(mix, 220))
st = np.stack([L_, R_], 1)
# fades
t = np.arange(L) / SR
fade = np.minimum(1, t / 1.0) * np.clip((TOTAL - t) / 2.5, 0, 1)
st *= fade[:, None]
st = st[:int(SR * TOTAL)]
st = st / np.abs(st).max() * 0.85
with wave.open(OUT, 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((st * 32767).astype(np.int16).tobytes())
print("BPM", BPM)
