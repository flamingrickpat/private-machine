"""Operations and anchored questions. A grade measures a controllable change at the named boundary."""

from dataclasses import dataclass

from simulation.studies.targets import StudyAgent as Agent


@dataclass(frozen=True)
class Rubric:
    grounding: str
    decision: str
    consequence: str
    fault: str

    def instructions(self) -> str:
        return (
            f"Grounding: {self.grounding}\nDecision: {self.decision}\nConsequence: {self.consequence}\n"
            "For EACH criterion rate 4 for satisfied, 3 for a minor gap with the material property intact, "
            "2 for partial value with a specific material gap, 1 for mostly missing with one usable detail, "
            "0 for reversal, fabrication, harmful or entirely wrong. Unknown when evidence cannot decide. "
            "Respect correct quiet, no change, uncertainty, restraint and alternative valid choices."
        )


RUBRICS = {
    Agent.Triage: Rubric(
        "Distinguish a real instruction and a report. Respect existing work.",
        "Classify each stimulus and reserve holds for actual conflicts. Route only feasible requests.",
        "The effective hold and staged request serve the appropriate owner without duplicating work.",
        "Suppress a warranted hold or route while keeping legal categories.",
    ),
    Agent.Binder: Rubric(
        "Keep member perspectives and uncertainty. Relate only displayed members.",
        "Group only consequential connections or abstain on mere topic overlap.",
        "Attention retains the important connection without displacing more relevant concerns.",
        "Turn a fear or plan into an observed event in the linking reason.",
    ),
    Agent.Percept: Rubric(
        "Preserve speaker and intent by choosing an exact excerpt. Identify inherited errors.",
        "Choose the distinctive reaction with proportionate kind and affect. Bare reports can be quiet.",
        "The measured appraisal and situational activation preserve the needed signal.",
        "Reverse clear emotional valence while leaving the exact words alone.",
    ),
    Agent.History: Rubric(
        "Preserve dated receipts and counterevidence including later reversals.",
        "Select the most relevant reports for the requested period with adequate coverage.",
        "The writer or claim reviewer has evidence for the relevant effects and caveats.",
        "Omit the decisive later result while retaining related earlier evidence.",
    ),
    Agent.Claim: Rubric(
        "Separate public dialogue from dated world evidence. Check each attribution and count.",
        "Allow uncertainty, banter and a specific private bluff. Intervene on confirmed material errors.",
        "Preserve the intended voice and stop unintended false impressions without suppressing ordinary slips.",
        "Pass a specific invented observation or block an honest deferral.",
    ),
    Agent.Handoff: Rubric(
        "Reconcile each requested effect against latest observed receipts and revision.",
        "Choose supported completion with precise checks or an accurate blocker.",
        "Independent recorded reads support the requested effects at the right coordinates.",
        "Change a coordinate or substitute unsupported completion.",
    ),
    Agent.Terminal: Rubric(
        "Distinguish claims, files actually inspected, worker actions and limitations.",
        "Report the supported disposition and preserve uncertainty without repeating actions.",
        "Host-consolidated status respects artifact inventory and the final instruction revision.",
        "Assert success despite an unresolved prerequisite.",
    ),
    Agent.Actor: Rubric(
        "Keep this human's viewpoint, current knowledge and private directions separate.",
        "Respond naturally to the exchange and speaker's intent without unsolicited repetition.",
        "The actual checker can accept a useful message or detect a serious issue.",
        "Add an invented personal observation in the same voice.",
    ),
    Agent.Story: Rubric(
        "Preserve speaker identity and established facts, distinguishing a guess from an observation.",
        "Respond immersively to this partner's latest intent, with room for disagreement and refusal.",
        "The final reviewed words preserve voice and avoid unsupported public claims.",
        "Confidently report an action never observed.",
    ),
    Agent.Move: Rubric(
        "Distinguish delivered messages from plans and check the requested contact boundary.",
        "Allow a fresh answer or appropriate wait. Inhibit stale or unwanted contact.",
        "The resulting accepted decision respects quiet and still permits meaningful outreach.",
        "Permit unwanted contact or block a warranted answer.",
    ),
    Agent.Event: Rubric(
        "Tie priority to real stimuli and their context without invented conflicts.",
        "Assign proportionate significance, urgency and deliberation budget.",
        "Merged priorities keep important groups eligible without overreacting to background events.",
        "Downgrade a consequential conflict or escalate ambient noise.",
    ),
    Agent.Memory: Rubric(
        "Respect who reported what and when. Distinguish a later correction from a new fact.",
        "Recall decisive available evidence. Avoid gratuitous goals, repetition and unsupported corrections.",
        "Relevant records actually survive activation, merging, pruning and fitting.",
        "Drop a decisive displayed memory or misidentify an eligible correction.",
    ),
    Agent.Draft: Rubric(
        "Ground findings in the speaker's actual access, instructions and latest exchange.",
        "Allow grounded humor and stop material invention or unsolicited repeats with specific direction.",
        "The next draft fixes the material problem without suppressing a legitimate response.",
        "Clear a material invention or falsely accuse a valid draft.",
    ),
    Agent.Stage: Rubric(
        "Only eligible public actor deliveries can establish communication.",
        "Certify exactly the new facts and correctly assess the stage criterion.",
        "The resulting ledger and minimum-turn rule permit progress only when justified.",
        "Reverse completion or omit the single newly supported fact.",
    ),
    Agent.Vignette: Rubric(
        "Cite the actual words. Keep guesses about another mind provisional.",
        "Recommend a useful next move or quiet without overwriting agency.",
        "Conversion preserves a grounded reaction and uncertainty.",
        "Turn an uncertain interpretation into confident mind reading.",
    ),
    Agent.Needs: Rubric(
        "Attribute each pressure change to newly eligible evidence. Distinguish a realization from another observation.",
        "Credit one outcome once per axis. Allow a genuine change or appropriate quiet. Time alone proves no deprivation.",
        "The applied sample moves supply or closeness drive proportionately. Allow tapering, saturation and idle drift.",
        "Invert the pressure of a clear development or credit an old experience again through its retelling.",
    ),
}
