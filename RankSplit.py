import torch
import torch.nn.functional as F


def kl_loss(logits_student, logits_teacher, temperature=1.0):
    return F.kl_div(
        F.log_softmax(logits_student / temperature, dim=1),
        F.softmax(logits_teacher / temperature, dim=1),
        reduction="batchmean",
    ) * temperature ** 2


def ranksplit_loss(logits_student, logits_teacher, target,
                   alpha=30.0, beta=20.0, temperature=1.0, target_weight=100.0):
    target = target.reshape(-1).long()
    teacher = logits_teacher.detach()
    p_s = F.softmax(logits_student / temperature, dim=1)
    p_t = F.softmax(teacher / temperature, dim=1)

    p_hat = p_t.gather(1, teacher.argmax(1, keepdim=True))
    p_c = p_s.gather(1, target.unsqueeze(1))
    tar = F.kl_div(
        torch.log(torch.cat([p_c, 1 - p_c], 1).clamp_min(1e-12)),
        torch.cat([p_hat, 1 - p_hat], 1),
        reduction="none",
    ).sum(1)

    gt = torch.zeros_like(p_s, dtype=torch.bool).scatter_(1, target.unsqueeze(1), True)
    gap = teacher - teacher.gather(1, target.unsqueeze(1))

    def cond_kl(mask):
        log_ps = F.log_softmax((logits_student / temperature).masked_fill(~mask, -1e9), 1)
        pt = F.softmax((teacher / temperature).masked_fill(~mask, -1e9), 1)
        kl = (pt * (pt.clamp_min(1e-12).log() - log_ps.masked_fill(~mask, 0.0))).sum(1)
        return torch.where(mask.any(1), kl, torch.zeros_like(kl))

    return ((target_weight * tar
             + alpha * cond_kl((gap >= 0) & ~gt)
             + beta * cond_kl((gap < 0) & ~gt)) * temperature ** 2).mean()
