"""Training objectives: DReG estimators of the multimodal ELBO.

- moe_dreg: mixture-of-experts posterior (MMVAE+, MMVAE++, CMVAE, CMVAE++);
- holder_dreg: Hölder-pooled posterior (Hölder+, Hölder++, CHölder+, CHölder++).
"""
import math

import torch
from numpy import prod

from utils import log_mean_exp


def compute_microbatch_split(x, K):
    """Largest microbatch size that fits in memory (heuristic for 12GB of GPU memory)."""
    S = int(1e8 * sum(1.0 / (K * prod(_x.size()[1:])) for _x in x))
    assert S > 0, "Cannot fit individual data in memory, consider smaller K"
    return min(x[0].size(0), S)


def _log_likelihood(px_u, x, llik_scaling):
    return px_u.log_prob(x).view(*px_u.batch_shape[:2], -1).mul(llik_scaling).sum(-1)


def _split_posteriors(model, qu_xs, detach):
    """Unimodal posteriors -> lists of q(z | x_m) and q(w | x_m), optionally with detached parameters."""
    qz_xs, qw_xs = [], []
    for r, qu_x in enumerate(qu_xs):
        vae = model.vaes[r]
        if model.params.hierarchical:
            qz_x, qw_x = qu_x["z"], qu_x["w"]
            if detach:
                qz_x = vae.qu_x(qz_x.loc.detach(), qz_x.scale.detach())
                qw_x = vae.qu_x(qw_x.loc.detach(), qw_x.scale.detach())
        else:
            mean, scale = vae.qu_x_params
            if detach:
                mean, scale = mean.detach(), scale.detach()
            w_mean, z_mean = model.split_latents(mean)
            w_scale, z_scale = model.split_latents(scale)
            qw_x = vae.qu_x(w_mean, w_scale)
            qz_x = vae.qu_x(z_mean, z_scale)
        qz_xs.append(qz_x)
        qw_xs.append(qw_x)
    return qz_xs, qw_xs


# ----------------------------------------------------------------------------------------------
# Mixture-of-experts posterior (MMVAE+ / CMVAE)
# ----------------------------------------------------------------------------------------------

def _moe_log_weights(model, x, K):
    qu_xs, px_us, uss = model(x, K)
    # As in the original MMVAE+ / CMVAE code, the posterior parameters are detached only with
    # hierarchical inference.
    qz_xs, qw_xs = _split_posteriors(model, qu_xs, detach=model.params.hierarchical)
    beta = model.params.beta
    lws = []
    for r in range(len(qz_xs)):
        ws, zs = model.split_latents(uss[r])
        lpz = model.log_prior_z(zs)
        lpw = model.pw(*model.pw_params()).log_prob(ws).sum(-1)
        lqz_x = log_mean_exp(torch.stack([qz_x.log_prob(zs).sum(-1) for qz_x in qz_xs]))
        lqw_x = qw_xs[r].log_prob(ws).sum(-1)
        lpx_u = torch.stack([_log_likelihood(px_u, x[d], model.vaes[d].llik_scaling)
                             for d, px_u in enumerate(px_us[r])]).sum(0)
        lws.append(lpx_u + beta * (lpz - lqz_x) + beta * (lpw - lqw_x))
    return torch.stack(lws), torch.stack(uss)


def moe_dreg(model, x, K=1):
    """DReG estimate of the mixture-of-experts objective (average over modalities outside the log)."""
    S = compute_microbatch_split(x, K)
    lw, uss = [], []
    for _x in zip(*[_x.split(S) for _x in x]):
        lw_mb, uss_mb = _moe_log_weights(model, _x, K)
        lw.append(lw_mb)
        uss.append(uss_mb)
    lw = torch.cat(lw, 2)
    uss = torch.cat(uss, 2)
    with torch.no_grad():
        grad_wt = (lw - torch.logsumexp(lw, 1, keepdim=True)).exp()
        if uss.requires_grad:
            uss.register_hook(lambda grad: grad_wt.unsqueeze(-1) * grad)
    return (grad_wt * lw).mean(0).sum()


# ----------------------------------------------------------------------------------------------
# Hölder-pooled posterior (Hölder+ / CHölder+)
# ----------------------------------------------------------------------------------------------

def _holder_log_weights(model, x, K):
    """Log importance weights of every mixture component of q_H(z | X).

    Returns lws (keys: m for the unimodal components, (i, j) for the pairwise ones), the latents
    uss, the log mixture weights of the components and the pairwise samples.
    """
    qu_xs, px_us, uss, pairwise = model(x, K)
    num_mods = len(model.vaes)

    # Mixture weights: 1/Z for unimodal components, 2 BC_ij / Z for pairwise ones,
    # with Z = M + 2 sum_{i<j} BC_ij.
    bcs = {key: d["bc_ij"] for key, d in pairwise.items()}
    log_norm = (float(num_mods) + 2.0 * torch.stack(list(bcs.values()), dim=0).sum(0) + 1e-12).log()
    log_w_single = {m: -log_norm for m in range(num_mods)}
    log_w_pairs = {key: math.log(2.0) - log_norm + bc.clamp_min(1e-12).log() for key, bc in bcs.items()}

    qz_xs, qw_xs = _split_posteriors(model, qu_xs, detach=True)

    def log_q_holder_z(zs):
        """log q_H(z | X) = log(sum_m q(z | x_m) + sum_{i<j} 2 sqrt(q(z | x_i) q(z | x_j))) - log Z."""
        log_q = [qz_x.log_prob(zs).sum(-1) for qz_x in qz_xs]
        singles = torch.logsumexp(torch.stack(log_q, dim=0), dim=0)
        pairs = [0.5 * (log_q[i] + log_q[j]) + math.log(2.0)
                 for i in range(num_mods) for j in range(i + 1, num_mods)]
        return torch.logaddexp(singles, torch.logsumexp(torch.stack(pairs, dim=0), dim=0)) - log_norm

    beta = model.params.beta
    lws = {}
    # Unimodal components: z, w inferred from modality r.
    for r in range(num_mods):
        ws, zs = model.split_latents(uss[r])
        lpz = model.log_prior_z(zs)
        lpw = model.pw(*model.pw_params()).log_prob(ws).sum(-1)
        lqz_x = log_q_holder_z(zs)
        lqw_x = qw_xs[r].log_prob(ws).sum(-1)
        lpx_u = torch.stack([_log_likelihood(px_u, x[d], model.vaes[d].llik_scaling)
                             for d, px_u in enumerate(px_us[r])]).sum(0)
        lws[r] = lpx_u + beta * (lpz - lqz_x) + beta * (lpw - lqw_x)

    # Pairwise components: z_ij from the pair, w_i and w_j from their own modalities.
    for (mi, mj), d in pairwise.items():
        z_ij = d["z_ij"]
        d["u_i"] = uss[mi].clone()  # separate copies so that DReG can reweight their gradients per component
        d["u_j"] = uss[mj].clone()
        w_i, _ = model.split_latents(d["u_i"])
        w_j, _ = model.split_latents(d["u_j"])
        lpz = model.log_prior_z(z_ij)
        pw = model.pw(*model.pw_params())
        lpw_i, lpw_j = pw.log_prob(w_i).sum(-1), pw.log_prob(w_j).sum(-1)
        lqz = log_q_holder_z(z_ij)
        lqw_i, lqw_j = qw_xs[mi].log_prob(w_i).sum(-1), qw_xs[mj].log_prob(w_j).sum(-1)
        lpx = torch.stack([_log_likelihood(px, x[d_mod], model.vaes[d_mod].llik_scaling)
                           for d_mod, px in d["recon"].items()], dim=0).sum(0)
        lws[(mi, mj)] = lpx + beta * (lpz - lqz) + beta * (lpw_i + lpw_j - lqw_i - lqw_j)

    return lws, torch.stack(uss), log_w_single, log_w_pairs, pairwise


def holder_dreg(model, x, K=1):
    """DReG estimate of the Hölder objective, with the mixture weights of the components outside K."""
    S = compute_microbatch_split(x, K)
    total = 0.0
    for _x in zip(*[_x.split(S) for _x in x]):
        lws, uss, log_w_single, log_w_pairs, pairwise = _holder_log_weights(model, _x, K)

        # Normalised importance weights over K per component, and the component weights.
        wk, wkey = {}, {}
        for key, lw in lws.items():
            log_w = log_w_pairs[key] if isinstance(key, tuple) else log_w_single[key]
            with torch.no_grad():
                wk[key] = (lw - torch.logsumexp(lw, dim=0, keepdim=True)).exp()
                wkey[key] = log_w.exp()

        # DReG gradient hooks: each latent is reweighted by the weights of the component it belongs to.
        for m in range(len(model.vaes)):
            if uss[m].requires_grad:
                uss[m].register_hook(lambda grad, w=wk[m]: w.unsqueeze(-1) * grad)
        for key, d in pairwise.items():
            for name in ("z_ij", "u_i", "u_j"):
                if d[name].requires_grad:
                    d[name].register_hook(lambda grad, w=wk[key]: w.unsqueeze(-1) * grad)

        mb_sum = 0.0
        for key, lw in lws.items():
            mb_sum = mb_sum + wkey[key] * (lw * wk[key]).sum(0)
        total = total + mb_sum.sum()
    return total

