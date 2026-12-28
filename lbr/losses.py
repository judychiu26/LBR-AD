"""Training objective: global cosine distance with hard-token mining.

For each reconstruction group, the loss is the mean (over the batch) of
1 - cos(target, reconstruction) computed on the flattened feature map. The
gradient of the reconstruction is then rescaled per token: tokens whose cosine
distance falls below the p-quantile ("easy" tokens) keep only a fraction
`factor` of their gradient. p ramps linearly from 0 to 0.9 over the first 1,000
iterations (Dinomaly).
"""

from functools import partial

import torch

P_FINAL = 0.9
P_RAMP_ITERS = 1000


def mining_ratio(it):
    return min(P_FINAL * it / P_RAMP_ITERS, P_FINAL)


def _scale_easy(grad, easy, factor):
    easy = easy.expand_as(grad)
    grad[easy] *= factor
    return grad


def hard_mined_cosine(targets, recons, p, factor):
    cos = torch.nn.CosineSimilarity()
    loss = 0
    for t, r in zip(targets, recons):
        t = t.detach()
        with torch.no_grad():
            dist = 1 - cos(t, r).unsqueeze(1)
        thresh = torch.topk(dist.reshape(-1), k=int(dist.numel() * (1 - p)))[0][-1]
        loss += torch.mean(1 - cos(t.reshape(t.shape[0], -1), r.reshape(r.shape[0], -1)))
        r.register_hook(partial(_scale_easy, easy=dist < thresh, factor=factor))
    return loss / len(targets)


def reconstruction_loss(model, image, it, objective="dsr", views=1, hm_factor=0.1):
    """Return (targets, loss) for one batch.

    objective="dsr" (all reported default runs): the sum of two hard-mined terms,
        each with mining factor 0.1. With `views=2` each term has its own forward
        pass (independent bottleneck dropout). With `views=1` (default) a single
        forward pass enters both terms, so the gradient hook is applied twice and
        easy tokens keep 0.1 x 0.1 = 1% of their gradient.
    objective="kview" (views/factor ablation): `views` independent forward passes,
        loss = (2 / views) * sum_k L(T, D_k) with mining factor `hm_factor`.
    """
    p = mining_ratio(it)
    if objective == "dsr":
        en, de_a = model(image)
        de_b = de_a if views == 1 else model(image)[1]
        assert views in (1, 2), views
        loss = hard_mined_cosine(en, de_a, p, 0.1) + hard_mined_cosine(en, de_b, p, 0.1)
        return en, loss
    if objective == "kview":
        outs = [model(image) for _ in range(views)]
        en = outs[0][0]
        first = (2.0 / views) * hard_mined_cosine(en, outs[0][1], p, hm_factor)
        rest = (sum((2.0 / views) * hard_mined_cosine(en, de, p, hm_factor) for _, de in outs[1:])
                if views > 1 else en[0].new_zeros(()))
        return en, first + rest
    raise ValueError(objective)
