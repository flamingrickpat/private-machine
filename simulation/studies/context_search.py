"""Bounded edits declared by the owning compiler recipe."""
from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler.overlay import PackingEdits, SparseOverlay
from simulation.studies.contracts import Recipe


def allowed_setting(spec: ResolvedSpec, name: str, target: float) -> float:
    """Snap a proposed coordinate to the source YAML's authored interval and step."""
    if name not in spec.tunables:
        raise ValueError(f"{name} is fixed by the active recipe.")
    for declaration in spec.declarations:
        if declaration.name != name:
            continue
        low, high = declaration.domain_min, declaration.domain_max
        if low is None or high is None or not declaration.tune:
            raise ValueError(f"{name} needs a tunable numeric interval.")
        proposed = min(high, max(low, target))
        if declaration.domain_step is not None:
            proposed = low + round((proposed - low)/declaration.domain_step)*declaration.domain_step
        return round(proposed, 12)
    raise ValueError(f"{name} has no declared domain.")


def alternatives(parent: Recipe, limit: int) -> list[Recipe]:
    """Test distinct context choices on the strongest instruction so far."""
    if parent.resolved is None or limit == 0:
        return []
    base = parent.resolved
    tunable = {d.name for d in base.declarations if d.tune and d.name in base.tunables
               and d.domain_min is not None and d.domain_max is not None}
    edits: list[PackingEdits] = []
    if "candidate_cap" in tunable:
        cap = int(allowed_setting(base, "candidate_cap", round(base.params.candidate_cap * 0.7)))
        edits.append(PackingEdits(candidate_cap=cap))
    if {"lexical_weight", "salience_weight"}.issubset(tunable):
        for weight in (0.75, 0.25):
            lexical = allowed_setting(base, "lexical_weight", weight)
            salience = allowed_setting(base, "salience_weight", 1 - weight)
            edits.append(PackingEdits(lexical_weight=lexical, salience_weight=salience))
    if "minimum_score" in tunable and base.params.minimum_score is not None:
        minimum = allowed_setting(base, "minimum_score", base.params.minimum_score * 0.75)
        edits.append(PackingEdits(minimum_score=minimum))
    if "candidate_cap" in tunable:
        cap = int(allowed_setting(base, "candidate_cap", round(base.params.candidate_cap * 1.3)))
        edits.append(PackingEdits(candidate_cap=cap))
    recipes: list[Recipe] = []
    for edit in edits:
        spec = SparseOverlay(params=edit).apply(base)
        if spec != base and len(recipes) < limit:
            if edit.candidate_cap is not None:
                title = f"Context limit {edit.candidate_cap}"
            elif edit.lexical_weight is not None:
                title = f"Context lexical {edit.lexical_weight}, salience {edit.salience_weight}"
            else:
                title = f"Context minimum score {edit.minimum_score}"
            recipes.append(Recipe.compiled(title, spec, parent.editable))
    return recipes
