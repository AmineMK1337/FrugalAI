"""Spatial SVD of 3x3 convolutions: the decomposition, its MAC count and its fusion for evaluation.

No side effects on import (no chdir, no device choice), so evaluation/evaluate.py can load this file.

Spatial SVD (Jaderberg et al., 2014, scheme 2). A KxK convolution W (N out, C in) is replaced by two convolutions with no
nonlinearity between them:
    vertical    Kx1, C -> r, stride (s, 1), padding (p, 0)
    horizontal  1xK, r -> N, stride (1, s), padding (0, p), with the original bias (none in ResNet-18)
The pair computes sum_r A[r, c, kh] B[n, r, kw] in place of W[n, c, kh, kw], i.e. the matrix
    M[(c, kh), (n, kw)] = W[n, c, kh, kw]        (C*K rows, N*K columns)
is approximated by A B^T of rank r. At full rank (r = K * min(C, N)) the pair is exact.

Data-optimized factors. The output error of column kw is (M_kw - A B_kw^T)^T u, where u is the vertical input patch
(C*K values at one position). With S = E[u u^T] = L L^T, the expected error summed over kw is ||L^T (M - A B^T)||_F^2,
minimized by the rank-r SVD of L^T M (whitened SVD): A = L^-T U_r sqrt(s), B = V_r sqrt(s). The horizontal factor is
then refitted by least squares on the real outputs (ridge, given the vertical conv), which also accounts for the
correlation between neighbouring columns that the whitened SVD ignores.

In the model the convolution becomes nn.Sequential(vertical, horizontal): standard modules only, so a saved whole model
loads without importing this file. fuse_decomposed() fuses such a model for evaluation (fuse_model() of torchvision's
quantizable ResNet expects a single Conv2d before each BatchNorm).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

BLOCK_CONVS = [f"layer{i}.{j}.conv{c}" for i in range(1, 5) for j in range(2) for c in (1, 2)]


def get_module(model, name):
    module = model
    for part in name.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def set_module(model, name, new):
    parent, last = name.rsplit(".", 1)
    setattr(get_module(model, parent), last, new)


def is_decomposed(module):
    return isinstance(module, nn.Sequential) and len(module) == 2 and \
        all(isinstance(m, nn.Conv2d) for m in module) and module[0].kernel_size[1] == 1


# ── Shapes and MACs ──────────────────────────────────────────────────────────

def conv_geometry(conv, h_in, w_in):
    """(h_out, w_out) of a Conv2d."""
    (kh, kw), (sh, sw), (ph, pw) = conv.kernel_size, conv.stride, conv.padding
    return (h_in + 2 * ph - kh) // sh + 1, (w_in + 2 * pw - kw) // sw + 1


def original_macs(conv, h_in, w_in):
    h, w = conv_geometry(conv, h_in, w_in)
    return conv.out_channels * conv.in_channels * conv.kernel_size[0] * conv.kernel_size[1] * h * w


def decomposed_macs(conv, rank, h_in, w_in):
    """MACs of the vertical + horizontal pair. The vertical conv keeps the full input width (stride only vertical)."""
    k, (sh, sw), (ph, pw) = conv.kernel_size[0], conv.stride, conv.padding
    h_out = (h_in + 2 * ph - k) // sh + 1
    w_out = (w_in + 2 * pw - k) // sw + 1
    return rank * conv.in_channels * k * h_out * w_in + conv.out_channels * rank * k * h_out * w_out


def full_rank(conv):
    return conv.kernel_size[0] * min(conv.in_channels, conv.out_channels)


# ── Factors ──────────────────────────────────────────────────────────────────

def weight_matrix(weight):
    """W (N, C, K, K) -> M (C*K, N*K), rows (c, kh), columns (n, kw)."""
    n, c, k, _ = weight.shape
    return weight.permute(1, 2, 0, 3).reshape(c * k, n * k)


def factors_to_weights(a, b, n, c, k):
    """A (C*K, r), B (N*K, r) -> vertical (r, C, K, 1), horizontal (N, r, 1, K)."""
    r = a.shape[1]
    return a.T.reshape(r, c, k, 1).contiguous(), b.reshape(n, k, r).permute(0, 2, 1).unsqueeze(2).contiguous()


def whitened_factors(weight, rank, cov=None, eps=1e-5):
    """Rank-r factors minimizing ||L^T (M - A B^T)|| (cov = L L^T); plain SVD of M when cov is None. float64."""
    n, c, k, _ = weight.shape
    m = weight_matrix(weight.double())
    if cov is None:
        u, s, vh = torch.linalg.svd(m, full_matrices=False)
        a, b = u[:, :rank] * s[:rank].sqrt(), vh[:rank].T * s[:rank].sqrt()
    else:
        cov = cov.double()
        cov = cov + eps * cov.diagonal().mean() * torch.eye(len(cov), dtype=cov.dtype, device=cov.device)
        lower = torch.linalg.cholesky(cov)
        u, s, vh = torch.linalg.svd(lower.T @ m, full_matrices=False)
        a = torch.linalg.solve_triangular(lower.T, u[:, :rank] * s[:rank].sqrt(), upper=True)
        b = vh[:rank].T * s[:rank].sqrt()
    return a, b


def build_pair(conv, vertical_weight, horizontal_weight):
    """nn.Sequential(vertical Kx1, horizontal 1xK) replacing conv (bias kept on the horizontal conv)."""
    k, (sh, sw), (ph, pw) = conv.kernel_size[0], conv.stride, conv.padding
    if conv.groups != 1 or conv.dilation != (1, 1) or conv.kernel_size[0] != conv.kernel_size[1]:
        raise ValueError(f"unsupported conv {conv}")
    rank = vertical_weight.shape[0]
    vertical = nn.Conv2d(conv.in_channels, rank, (k, 1), stride=(sh, 1), padding=(ph, 0), bias=False)
    horizontal = nn.Conv2d(rank, conv.out_channels, (1, k), stride=(1, sw), padding=(0, pw),
                           bias=conv.bias is not None)
    device, dtype = conv.weight.device, conv.weight.dtype
    vertical.weight.data.copy_(vertical_weight.to(device, dtype))
    horizontal.weight.data.copy_(horizontal_weight.to(device, dtype))
    if conv.bias is not None:
        horizontal.bias.data.copy_(conv.bias.data)
    return nn.Sequential(vertical, horizontal).to(device)


def vertical_patches(x, conv):
    """Vertical input patches of conv: (C*K, positions), rows (c, kh) as in weight_matrix."""
    k, (sh, _), (ph, _) = conv.kernel_size[0], conv.stride, conv.padding
    patches = F.unfold(x, (k, 1), padding=(ph, 0), stride=(sh, 1))  # (B, C*K, H_out * W_in)
    return patches.transpose(0, 1).reshape(patches.shape[1], -1)


def horizontal_patches(z, conv):
    """Horizontal input patches of the 1xK conv (conv = that horizontal conv) from the vertical output z:
    (r*K, positions), rows (r, kw)."""
    k, (_, sw), (_, pw) = conv.kernel_size[1], conv.stride, conv.padding
    patches = F.unfold(z, (1, k), padding=(0, pw), stride=(1, sw))
    return patches.transpose(0, 1).reshape(patches.shape[1], -1)


# ── Fusion for evaluation ────────────────────────────────────────────────────

def fuse_decomposed(model):
    """In place, eval mode. For every BasicBlock with a decomposed conv: fold each BatchNorm into the conv before it
    (the horizontal conv of a pair, or the plain conv), BatchNorm -> Identity, downsample Conv-BN fused, and that block's
    fuse_model() made a no-op, so model.fuse_model() still fuses the stem and every untouched block. Numerics are those
    of fuse_model(): a fused Conv-BN(-ReLU) is conv with folded weights, then the same ReLU."""
    model.eval()
    for block in [m for m in model.modules() if hasattr(m, "conv1") and hasattr(m, "bn2")]:
        if not (is_decomposed(block.conv1) or is_decomposed(block.conv2)):
            continue
        for conv_name, bn_name in (("conv1", "bn1"), ("conv2", "bn2")):
            conv, bn = getattr(block, conv_name), getattr(block, bn_name)
            if is_decomposed(conv):
                setattr(block, conv_name, nn.Sequential(conv[0], fuse_conv_bn_eval(conv[1], bn)))
            else:
                setattr(block, conv_name, fuse_conv_bn_eval(conv, bn))
            setattr(block, bn_name, nn.Identity())
        if block.downsample is not None and isinstance(block.downsample[1], nn.BatchNorm2d):
            block.downsample = nn.Sequential(fuse_conv_bn_eval(block.downsample[0], block.downsample[1]))
        block.fuse_model = lambda *args, **kwargs: None  # instance attribute: this block is already fused
    return model
