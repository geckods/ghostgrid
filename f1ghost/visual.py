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


def pictures(path, first, count, every=1):
    """Grey pictures ``first, first + every, ...`` (frame numbers), decoded and scaled on the card."""
    vf = f"select='not(mod(n,{every}))',scale_cuda={W}:{H}:interp_algo=bicubic,hwdownload,format=nv12"
    cmd = ["ffmpeg", "-v", "error", "-threads", "1", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-ss", f"{(first + .5) / 50:.4f}", "-i", str(path),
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

    def __init__(self, n=1024):
        import torch
        from transformers import SuperPointForKeypointDetection
        self.torch, self.n = torch, n
        self.net = SuperPointForKeypointDetection.from_pretrained(MODELS / "superpoint", local_files_only=True).eval().cuda().half()
        self.free = torch.from_numpy(~car_mask()[:ROWS]).cuda()

    def __call__(self, grey):
        torch, F_ = self.torch, self.torch.nn.functional
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(grey[:, :ROWS])).cuda()[:, None].half() / 255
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

    def __init__(self, layers=9, threshold=.1):
        import torch
        from transformers import LightGlueForKeypointMatching
        self.torch, self.threshold = torch, threshold
        self.net = LightGlueForKeypointMatching.from_pretrained(MODELS / "lightglue_superpoint", local_files_only=True).eval().cuda()
        self.net.depth_confidence = self.net.width_confidence = -1
        self.net.num_layers = layers

    def __call__(self, ka, da, sa, kb, db, sb):
        """For every point of A the index in B or -1, and the match score."""
        torch = self.torch
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            m, s, *_ = self.net._match_image_pair(torch.stack([ka, kb], 1), torch.stack([da.float(), db.float()], 1), ROWS, W, mask=torch.stack([sa > 0, sb > 0], 1).int())
        m, s = m.reshape(len(ka), 2, -1)[:, 0], s.reshape(len(ka), 2, -1)[:, 0]
        return torch.where(s > self.threshold, m, torch.full_like(m, -1)), s
