"""Feature distillation to the frozen (LoRA-free) CheXFound (Section 5.4)."""
import torch.nn.functional as F


def feature_distill(s_cls, s_P, t_cls, t_P):
    """1 - cos(h_cls_s, h_cls_t) + mean_n (1 - cos(P_s_n, P_t_n)), averaged over the batch."""
    l_cls = 1 - F.cosine_similarity(s_cls.float(), t_cls.float(), dim=-1)
    l_p = (1 - F.cosine_similarity(s_P.float(), t_P.float(), dim=-1)).mean(-1)
    return (l_cls + l_p).mean()
