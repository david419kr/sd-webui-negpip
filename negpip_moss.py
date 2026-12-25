"""Adapter for flyfront/sd-forge-negpip 0570f23; see LICENSE.flyfront.

The compile hook and negative-pattern helper below are copied from that revision.
"""
import math
import re
from contextvars import ContextVar
from functools import wraps

# V-Scaling is scoped to each MOSS conditioning call, as in the reference.
_V_SCALING = ContextVar("negpip_moss_v_scaling", default=0.0)

NEG_PATTERN = re.compile(r"\(\s*(?:[^\\(:)]|\\[\(\)])+?\s*\:\s*-\s*\d*\.?\d+\s*\)")

def has_negative(prompt: str) -> bool:
    return bool(re.search(NEG_PATTERN, prompt))

def _hook_compile_conditions(remove: bool):
    if remove:
        if hasattr(condition, "orig_forward"):
            condition.compile_conditions = condition.orig_forward
            sampling_function.compile_conditions = condition.orig_forward
            del condition.orig_forward
        return

    condition.orig_forward = condition.compile_conditions

    @wraps(condition.orig_forward)
    def compile_conditions(cond):
        if cond is None:
            return None

        if isinstance(cond, dict) and "crossattn" in cond and "vector" not in cond:
            cross_attn = cond["crossattn"]
            model_conds = {"c_crossattn": condition.ConditionCrossAttn(cross_attn)}
            if "c_negpip_mask" in cond:
                model_conds["c_negpip_mask"] = condition.Condition(
                    cond["c_negpip_mask"]
                )
            return [dict(cross_attn=cross_attn, model_conds=model_conds)]

        return condition.orig_forward(cond)

    condition.compile_conditions = compile_conditions
    sampling_function.compile_conditions = compile_conditions

def normalize_v_scaling(enabled, strength) -> float:
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() in {"1", "true", "yes", "on"}
    elif not isinstance(enabled, bool):
        enabled = enabled == 1

    if not enabled:
        return 0.0

    try:
        strength = float(strength)
    except (TypeError, ValueError):
        return 0.0

    if not math.isfinite(strength):
        return 0.0

    return max(0.0, min(2.0, strength))

class MossNegPiP:
    def __init__(self, model, v_scaling=1.0):
        self.model = model
        self.diffusion = model.forge_objects.unet.model.diffusion_model
        self.v_scaling = normalize_v_scaling(True, v_scaling)
        self.installed = False

    @staticmethod
    def any_weighted(model, processing):
        from negpip_moss_flyfront import any_weighted
        return any_weighted(model, processing)

    def install(self):
        global condition, sampling_function
        from backend.sampling import condition, sampling_function
        import negpip_moss_flyfront as reference

        self.reference = reference
        backend = reference._resolve(self.model, self.diffusion)
        problem = backend.unsupported() if backend is not None else "unknown MOSS backend"
        if problem is not None:
            raise RuntimeError(f"NegPiP MOSS: {problem}")
        self.previous_backend = reference._BACKEND
        reference._BACKEND = backend
        self.installed = True
        try:
            reference._hook_get_learned_conditioning(self.model, False)
            conditioning = self.model.get_learned_conditioning

            @wraps(conditioning)
            def scoped_conditioning(*args, **kwargs):
                token = _V_SCALING.set(self.v_scaling)
                try:
                    return conditioning(*args, **kwargs)
                finally:
                    _V_SCALING.reset(token)

            self.model.get_learned_conditioning = scoped_conditioning
            reference._hook_dit_forward(self.diffusion, False)
            reference._hook_block_forwards(self.diffusion, False)
            _hook_compile_conditions(False)
        except Exception:
            self.restore()
            raise

    def restore(self):
        if not self.installed:
            return
        self.reference._hook_block_forwards(self.diffusion, True)
        self.reference._hook_dit_forward(self.diffusion, True)
        self.reference._hook_get_learned_conditioning(self.model, True)
        _hook_compile_conditions(True)
        self.reference._BACKEND = self.previous_backend
        self.installed = False
