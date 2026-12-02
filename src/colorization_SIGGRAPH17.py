"""Restore + colorize a folder of gray / sepia / color photos.
Usage: python colorization_SIGGRAPH17.py IN_DIR OUT_DIR WEIGHTS.pth [CLEAN_DIR]
CLEAN_DIR (optional): folder with the clean originals (<name>.png); they are added as a third panel in OUT_DIR/compare.
"""
import sys, os, glob, cv2, numpy as np, torch, torch.nn as nn
torch.set_num_threads(4)

def C(i, o, k=3, d=1): return nn.Conv2d(i, o, k, 1, d if k == 3 else 0, dilation=d)
R = lambda: nn.ReLU(True)

class SIGGRAPH17(nn.Module):
    def __init__(s):
        super().__init__()
        B = nn.BatchNorm2d
        s.model1 = nn.Sequential(C(4,64),R(),C(64,64),R(),B(64))
        s.model2 = nn.Sequential(C(64,128),R(),C(128,128),R(),B(128))
        s.model3 = nn.Sequential(C(128,256),R(),C(256,256),R(),C(256,256),R(),B(256))
        s.model4 = nn.Sequential(C(256,512),R(),C(512,512),R(),C(512,512),R(),B(512))
        s.model5 = nn.Sequential(C(512,512,d=2),R(),C(512,512,d=2),R(),C(512,512,d=2),R(),B(512))
        s.model6 = nn.Sequential(C(512,512,d=2),R(),C(512,512,d=2),R(),C(512,512,d=2),R(),B(512))
        s.model7 = nn.Sequential(C(512,512),R(),C(512,512),R(),C(512,512),R(),B(512))
        s.model8up = nn.Sequential(nn.ConvTranspose2d(512,256,4,2,1))
        s.model3short8 = nn.Sequential(C(256,256))
        s.model8 = nn.Sequential(R(),C(256,256),R(),C(256,256),R(),B(256))
        s.model9up = nn.Sequential(nn.ConvTranspose2d(256,128,4,2,1))
        s.model2short9 = nn.Sequential(C(128,128))
        s.model9 = nn.Sequential(R(),C(128,128),R(),B(128))
        s.model10up = nn.Sequential(nn.ConvTranspose2d(128,128,4,2,1))
        s.model1short10 = nn.Sequential(C(64,128))
        s.model10 = nn.Sequential(R(),C(128,128),nn.LeakyReLU(0.2))
        s.model_class = nn.Sequential(nn.Conv2d(256,529,1))
        s.model_out = nn.Sequential(nn.Conv2d(128,2,1),nn.Tanh())
    def forward(s, L):
        x = torch.cat([(L-50)/100, L*0, L*0, L*0], 1)
        c1 = s.model1(x); c2 = s.model2(c1[:,:,::2,::2]); c3 = s.model3(c2[:,:,::2,::2])
        c4 = s.model4(c3[:,:,::2,::2]); c7 = s.model7(s.model6(s.model5(c4)))
        c8 = s.model8(s.model8up(c7) + s.model3short8(c3))
        c9 = s.model9(s.model9up(c8) + s.model2short9(c2))
        c10 = s.model10(s.model10up(c9) + s.model1short10(c1))
        return s.model_out(c10) * 110

def classify(bgr):
    small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.medianBlur(small, 5), cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[...,1]-128, lab[...,2]-128
    chroma = np.hypot(a, b)
    if np.percentile(chroma, 90) < 4: return "gray"
    hue = np.degrees(np.arctan2(b, a))[chroma > 5]
    if hue.size < 0.05*chroma.size: return "gray"
    spread = np.percentile(hue, 95) - np.percentile(hue, 5)
    # sepia/toned prints: one warm hue (yellow-brown, ~60-115 deg in Lab) everywhere
    return "sepia" if spread < 45 and 60 <= np.median(hue) <= 115 else "color"

def artifact_mask(gray):
    """Conservative mask of bright scratches, cracks and dust specks.
    Scene highlights (snow, ice, sun) are textured or wide; scratches are thin, long and flat."""
    from skimage.morphology import skeletonize
    g = cv2.medianBlur(gray, 3)
    keep = np.zeros_like(gray)
    ell = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    # 1) wide cracks: strong top-hat + smooth interior, measured by mean stroke width
    th41 = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, ell(41))
    lap = cv2.blur(np.abs(cv2.Laplacian(g.astype(np.float32), cv2.CV_32F)), (5, 5))
    m = ((th41 > 45) & (lap < np.percentile(lap, 60))).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    sk = skeletonize(m > 0)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        comp = lab[y:y+h, x:x+w] == i
        L = sk[y:y+h, x:x+w][comp].sum()
        if L > 80 and a / max(L, 1) < 22 and a < 0.3 * w * h:
            keep[y:y+h, x:x+w][comp] = 1
    # 2) thin scratches: long, narrow, sparse components
    th31 = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, ell(31))
    n, lab, st, _ = cv2.connectedComponentsWithStats((th31 > 40).astype(np.uint8), 8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if max(w, h) > 40 and a / max(w, h) < 10 and a < 0.25 * w * h:
            keep[lab == i] = 1
    # 3) isolated, very bright round dust specks
    n, lab, st, _ = cv2.connectedComponentsWithStats((th31 > 80).astype(np.uint8), 8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 6 <= a < 150 and a > 0.5 * w * h and max(w, h) < 2 * min(w, h):
            keep[lab == i] = 1
    return cv2.dilate(keep, np.ones((7, 7), np.uint8))

def restore(bgr):
    mask = np.zeros(bgr.shape[:2], np.uint8)   # scratch removal disabled (artifact_mask kept for later use)
    bgr = cv2.fastNlMeansDenoisingColored(bgr, None, 5, 5, 7, 21)
    return bgr, mask

def autocontrast_L(lab):
    L = lab[..., 0]
    lo, hi = np.percentile(L, 0.2), np.percentile(L, 99.9)
    lab[..., 0] = np.clip((L - lo) * 100 / max(hi - lo, 1), 0, 100)
    return lab

def colorize(net, bgr, sat=1.25):
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    lab = autocontrast_L(lab)
    Ls = cv2.resize(lab[..., 0], (256, 256), interpolation=cv2.INTER_AREA)
    with torch.no_grad():
        ab = net(torch.from_numpy(Ls)[None, None])[0].permute(1, 2, 0).numpy()
    ab = cv2.resize(ab, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_CUBIC) * sat
    out = np.dstack([lab[..., 0], ab]).astype(np.float32)
    return (np.clip(cv2.cvtColor(out, cv2.COLOR_LAB2BGR), 0, 1) * 255).astype(np.uint8)

def enhance_color(bgr):
    """Real colour photo: keep true colours, restore contrast and a little saturation."""
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    lab = autocontrast_L(lab); lab[..., 1:] *= 1.2
    return (np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0, 1) * 255).astype(np.uint8)

def cap_chroma(bgr, cap):
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    k = np.minimum(1, cap / np.maximum(np.hypot(lab[..., 1], lab[..., 2]), 1e-6))
    lab[..., 1] *= k; lab[..., 2] *= k
    return (np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0, 1) * 255).astype(np.uint8)

if __name__ == "__main__":
    src, dst, w = sys.argv[1:4]
    os.makedirs(dst, exist_ok=True)
    net = SIGGRAPH17(); net.load_state_dict(torch.load(w, map_location="cpu"), strict=True); net.eval()
    for p in sorted(glob.glob(os.path.join(src, "*")), key=lambda p: (len(p), p)):
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None: continue
        kind = classify(img)
        clean, mask = restore(img)
        name = os.path.splitext(os.path.basename(p))[0]
        if kind == "color":
            out = enhance_color(clean)
        else:
            out = colorize(net, clean)
        cv2.imwrite(os.path.join(dst, f"{name}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        h = 400; s = lambda im: cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
        panels = [("damaged", s(img)), ("restored", s(out))]
        if len(sys.argv) > 4:                  # optional 4th argument: folder with the clean originals (<name>.png)
            ref = cv2.imread(os.path.join(sys.argv[4], f"{name}.png"), cv2.IMREAD_COLOR)
            if ref is not None: panels.append(("original", s(ref)))
        for label, im in panels: cv2.putText(im, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        os.makedirs(os.path.join(dst, "compare"), exist_ok=True)
        cv2.imwrite(os.path.join(dst, "compare", f"{name}.jpg"), np.hstack([im for _, im in panels]))
        print(f"{name}: {kind}", flush=True)
