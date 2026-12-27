"""Shared frozen probes for the L4 audit and LR3 diagnostics."""
import math

import torch
from torch.nn import functional as F
from ..train import TwinLiteLoss, TverskyLoss, DiceLoss


DEFAULT = dict(lane_loss="tversky",tversky_alpha=.9,tversky_beta=.1,
               lane_overlap_weight=1.,lane_focal_gamma=2.)


def loss_recipe(args):
    if not DEFAULT.keys() <= args.keys() or args["lane_loss"] not in ("dice","tversky"):
        raise ValueError("Expected a g3 checkpoint with an explicit lane loss recipe")
    if any(not math.isfinite(args[k]) or args[k]<0 for k in DEFAULT if k!="lane_loss"):
        raise ValueError("Invalid lane loss settings")
    if args["lane_loss"]=="tversky" and args["tversky_alpha"]+args["tversky_beta"]==0:
        raise ValueError("Missing Tversky penalties")
    return {k:args[k] for k in DEFAULT}


def components(z, y):
    bce = F.binary_cross_entropy_with_logits(z,y,reduction="none")
    return {"focal": ((1-torch.exp(-bce)).square()*bce).mean((1,2)),
            "bce": bce.mean((1,2)), "tv90":TverskyLoss(.9,.1)(z,y,False),
            "tv70":TverskyLoss(.7,.3)(z,y,False), "dice":DiceLoss()(z,y,False)}


def gradients(model, features, size, targets, recipe=None):
    """Per-image losses and sensitivities on fully supervised BDD frames."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Loss diagnostics require frozen evaluation mode")
    recipe = DEFAULT if recipe is None else recipe
    road,y,ego = targets
    if not all(((t==0)|(t==1)).all() for t in targets):
        raise ValueError("Expected complete binary BDD targets")
    decoder = model.lane_decoder
    with torch.enable_grad():
        f2,f4,f8 = features
        shared = f8.detach().requires_grad_()
        args = f2,f4,shared,size
        r,l,e = model.drivable_decoder(*args),decoder(*args),model.ego_decoder(*args)
        criterion = TwinLiteLoss(**recipe)
        losses = criterion(r,l,road,y,pred_ego=e,target_ego=ego)
        z = l[:,0]
        terms = components(z,y.float())
        bce = F.binary_cross_entropy_with_logits(z,y.float(),reduction="none")
        terms["pixel"] = ((1-torch.exp(-bce))**criterion.lane_focal_gamma*bce).mean((1,2))
        terms["overlap"] = criterion.lane_overlap_weight*criterion.lane_overlap(z,y.float(),reduce=False)
        terms["current"] = terms["pixel"]+terms["overlap"]
        if not torch.allclose(terms["current"].mean(),losses["lane"],atol=1e-6):
            raise ValueError("Lane reduction mismatch")
        out = {}
        for key,v in terms.items():
            g = torch.autograd.grad(v.sum(),z,retain_graph=True)[0].abs()
            out[key] = v.detach()
            for suffix,mask in (("fg",y==1),("bg",y==0)):
                out[key+"_"+suffix] = (g*mask).sum((1,2))
        for task,loss in losses.items():
            g = torch.autograd.grad(loss*len(y),shared,retain_graph=True)[0]
            out["norm_"+task] = g.flatten(1).norm(dim=1)
    return z.detach(),out
