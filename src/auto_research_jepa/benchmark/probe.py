"""Fixed: the score, the accuracy of a linear probe on frozen features."""

import torch
import torch.nn.functional as F

from auto_research_jepa.benchmark.data import NUM_CLASSES
from auto_research_jepa.benchmark.preprocessing import normalize

MAX_FEATURE_DIM = 512     # the probe sees at most this many features per image


@torch.no_grad()
def extract_features(encoder, x, batch_size=500):
    """Frozen features for uint8 images. The encoder must return (B, D), D <= 512."""
    out = []
    for i in range(0, x.size(0), batch_size):
        f = encoder(normalize(x[i : i + batch_size]))
        if f.ndim != 2 or f.size(1) > MAX_FEATURE_DIM:
            raise ValueError(f"features must be (B, D) with D <= {MAX_FEATURE_DIM}, got {tuple(f.shape)}")
        out.append(f.float())
    out = torch.cat(out)
    if not torch.isfinite(out).all():
        raise ValueError("features contain NaN or Inf")
    return out


def linear_probe(encoder, train, heldout):
    """
    Accuracy of a linear classifier on frozen features.

    Features are standardized with training statistics. The classifier is multinomial
    logistic regression with a fixed L2 penalty, solved with full-batch L-BFGS, so the
    probe has no learning rate, no schedule and no random seed.
    """
    was_training = encoder.training
    encoder.eval()
    try:
        ftr, fte = extract_features(encoder, train[0]), extract_features(encoder, heldout[0])
    finally:
        encoder.train(was_training)
    mu, sd = ftr.mean(0), ftr.std(0).clamp_min(1e-6)
    ftr, fte = (ftr - mu) / sd, (fte - mu) / sd

    W = torch.zeros(ftr.size(1), NUM_CLASSES, device=ftr.device, requires_grad=True)
    b = torch.zeros(NUM_CLASSES, device=ftr.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=100, history_size=10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(ftr @ W + b, train[1]) + 5e-4 * W.square().sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    with torch.no_grad():
        return ((fte @ W + b).argmax(1) == heldout[1]).float().mean().item()
