"""Points that can be recognised again from another car, lap or hour (SuperPoint), and which of them are the same (LightGlue).
Needs torch, transformers and an NVIDIA card. Used where the circuit has walls and houses rather than long painted lines."""
import os
import subprocess

import numpy as np

from . import fetch
from .onboard import BOXES, CAR_POLY

os.environ.setdefault("HF_HUB_OFFLINE", "1")
W, H, ROWS = 1280, 720, 496                      # pictures are read at 1280 x 720; below row 496 everything is the car itself
K = 1280 / 1812                                  # from the pixels of the race modules (1818 x 1032 with a border of 6 and 9)
F, CX, CY = 926.0 * K, (912.0 - 6) * K, (517.5 - 9) * K
MODELS = fetch.DATA_ROOT / "external"


def car_mask():
    """True where the picture shows the car itself or a logo, with some margin."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import binary_dilation
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    d.polygon([((x - 6) * K, (y - 9) * K) for x, y in CAR_POLY], fill=1)
    for x0, y0, x1, y1 in BOXES:
        d.rectangle(((x0 - 6) * K, (y0 - 9) * K, (x1 - 6) * K, (y1 - 9) * K), fill=1)
    return binary_dilation(np.array(im, bool), iterations=8)


def rear_mask():
    """The same for the camera that looks back: rear wing, its light, wheels."""
    m = np.zeros((H, W), bool)
    m[424:, 325:1105] = True
    m[380:424, 630:730] = True
    m[575:] = True
    for x0, y0, x1, y1 in BOXES[-2:] if len(BOXES) >= 2 else ():
        m[int((y0 - 9) * K) - 8:int((y1 - 9) * K) + 8, int((x0 - 6) * K) - 8:int((x1 - 6) * K) + 8] = True
    m[25:75, 90:195] = m[25:75, 1060:1220] = True          # F1 and F1 TV signs
    return m


_FRAMES = {}


def ahead(path, first, count):
    """Asks the disk for the whole stretch in one go; several videos read in small pieces at once make it seek all the time."""
    path = str(path)
    if path not in _FRAMES:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=nb_frames", "-of", "csv=p=0", path], capture_output=True, text=True).stdout
        _FRAMES[path] = int(out.strip().strip(",") or 0)
    total, size = _FRAMES[path], os.path.getsize(path)
    if not total:
        return
    a, b = max(0, int((first - 200) / total * size) - (2 << 20)), int((first + count + 200) / total * size) + (2 << 20)
    with open(path, "rb") as f:
        for x in range(a, min(b, size), 8 << 20):
            os.posix_fadvise(f.fileno(), x, 8 << 20, os.POSIX_FADV_WILLNEED)


def pictures(path, first, count, every=1, card=True):
    """Grey pictures ``first, first + every, ...`` (frame numbers), decoded and scaled on the card or on the processor."""
    if count * every > 400:
        ahead(path, first, count * every)
    head = ["ffmpeg", "-v", "error", "-threads", "1" if card else "2"]
    if card:
        vf = f"select='not(mod(n,{every}))',scale_cuda={W}:{H}:interp_algo=bicubic,hwdownload,format=nv12"
        head += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    else:
        vf = f"select='not(mod(n,{every}))',scale={W}:{H}:flags=bicubic,format=nv12"
    cmd = head + ["-ss", f"{(first + .5) / 50:.4f}", "-i", str(path),
                  "-frames:v", str(count), "-vf", vf, "-vsync", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    size = W * H
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=size) as p:
        for _ in range(count):
            b = p.stdout.read(size)
            if len(b) < size:
                break
            yield np.frombuffer(b, np.uint8).reshape(H, W)


class Points:
    """SuperPoint on batches: always ``n`` points per picture (score 0 where there were fewer)."""

    def __init__(self, n=1024, mask=None, rows=ROWS):
        import torch
        from transformers import SuperPointForKeypointDetection
        self.torch, self.n, self.rows = torch, n, rows
        self.net = SuperPointForKeypointDetection.from_pretrained(MODELS / "superpoint", local_files_only=True).eval().cuda().half().to(memory_format=torch.channels_last)
        self.free = torch.from_numpy(~(car_mask() if mask is None else mask)[:rows]).cuda()

    def __call__(self, grey):
        torch, F_ = self.torch, self.torch.nn.functional
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(grey[:, :self.rows])).cuda()[:, None].half() / 255
            h = self.net.encoder(x, output_hidden_states=False, return_dict=True)[0]
            dec = self.net.keypoint_decoder
            s = dec.conv_score_b(dec.relu(dec.conv_score_a(h))).float().softmax(1)[:, :-1]
            b, _, hh, ww = s.shape
            s = s.permute(0, 2, 3, 1).reshape(b, hh, ww, 8, 8).permute(0, 1, 3, 2, 4).reshape(b, hh * 8, ww * 8)
            top = F_.max_pool2d(s[:, None], 9, 1, 4)[:, 0]
            s = torch.where((s == top) & self.free, s, torch.zeros_like(s))
            v, i = s.reshape(b, -1).topk(self.n, 1)
            xy = torch.stack([i % (ww * 8), i // (ww * 8)], -1).float()
            des = self.net.descriptor_decoder
            d = des.conv_descriptor_b(des.relu(des.conv_descriptor_a(h))).float()
            d = F_.normalize(d, dim=1)
            g = torch.stack([(xy[..., 0] - 3.5) / (ww * 8 - 4.5), (xy[..., 1] - 3.5) / (hh * 8 - 4.5)], -1) * 2 - 1
            d = F_.normalize(F_.grid_sample(d, g[:, None], mode="bilinear", align_corners=True)[:, :, 0], dim=1).transpose(1, 2)
            return xy, d.half(), torch.where(v > .005, v, torch.zeros_like(v))


class Matcher:
    """LightGlue on batches of pairs that all have the same number of points."""

    def __init__(self, layers=int(os.environ.get("GHOSTGRID_LAYERS", 9)), threshold=.1, size=(ROWS, W)):
        import torch
        from transformers import LightGlueForKeypointMatching
        from transformers.models.lightglue.modeling_lightglue import normalize_keypoints
        self.torch, self.threshold, self.scale, self.size = torch, threshold, normalize_keypoints, size
        self.net = LightGlueForKeypointMatching.from_pretrained(MODELS / "lightglue_superpoint", local_files_only=True).eval().cuda().half()
        self.layers = list(self.net.transformer_layers)[:layers]
        for m in self.net.modules():                      # without a mask the library would let points see only the ones before them
            if hasattr(m, "is_causal"):
                m.is_causal = False

    def __call__(self, ka, da, sa, kb, db, sb):
        """For every point of A the index in B or -1, and the match score. Same answers as the library's own path (99.8 %), 1.5 times as fast."""
        torch, (b, n) = self.torch, ka.shape[:2]
        with torch.no_grad():
            k = self.scale(torch.stack([ka, kb], 1).reshape(2 * b, n, 2).float(), *self.size).half()
            d, e = self.net._keypoint_processing(torch.stack([da, db], 1).reshape(2 * b, n, -1).half(), k)
            for layer in self.layers:
                d = layer(d, e[0], attention_mask=None)[0]
            m, s = self.net._get_keypoint_matching(d, None, len(self.layers) - 1)
        m, s = m.reshape(b, 2, n)[:, 0], s.reshape(b, 2, n)[:, 0]
        ok = (s > self.threshold) & (sa > 0) & (torch.gather(sb, 1, m.clamp(min=0)) > 0)
        return torch.where(ok, m, torch.full_like(m, -1)), s
