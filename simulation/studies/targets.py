"""Named workflow decisions and their concrete replay owners for the ghost optimizer."""
from enum import StrEnum

from simulation.studies.actor import ActorStudy
from simulation.studies.binder import BinderStudy
from simulation.studies.claim import ClaimStudy
from simulation.studies.cycle import EventStudy, MemoryStudy
from simulation.studies.director import DraftStudy, StageStudy
from simulation.studies.handoff import HandoffStudy
from simulation.studies.history import HistoryStudy
from simulation.studies.move import MoveStudy
from simulation.studies.needs import NeedsStudy
from simulation.studies.percept import PerceptStudy
from simulation.studies.story import StoryStudy
from simulation.studies.terminal import TerminalStudy
from simulation.studies.triage import TriageStudy
from simulation.studies.vignette import VignetteStudy

type Target = (
    TriageStudy
    | BinderStudy
    | PerceptStudy
    | HistoryStudy
    | ClaimStudy
    | HandoffStudy
    | TerminalStudy
    | ActorStudy
    | StoryStudy
    | MoveStudy
    | EventStudy
    | MemoryStudy
    | DraftStudy
    | StageStudy
    | VignetteStudy
    | NeedsStudy
)


class StudyAgent(StrEnum):
    Triage = "input_triage"
    Binder = "structure_binder"
    Percept = "codelet_percept_conversion"
    History = "minecraft_history"
    Claim = "public_speech_claim_review"
    Handoff = "minecraft_goal_handoff"
    Terminal = "tool_terminal_report"
    Actor = "participant_actor"
    Story = "dialogue_story"
    Move = "social_move_inhibition"
    Event = "cycle_event_triage"
    Memory = "cycle_memory_selection"
    Draft = "actor_draft_check"
    Stage = "stage_director"
    Vignette = "tom_vignette"
    Needs = "needs_appraisal"

    def target(self) -> Target:
        """Return the concrete replay owner for this invocation."""
        match self:
            case StudyAgent.Binder:
                return BinderStudy()
            case StudyAgent.Percept:
                return PerceptStudy()
            case StudyAgent.History:
                return HistoryStudy()
            case StudyAgent.Claim:
                return ClaimStudy()
            case StudyAgent.Handoff:
                return HandoffStudy()
            case StudyAgent.Terminal:
                return TerminalStudy()
            case StudyAgent.Actor:
                return ActorStudy()
            case StudyAgent.Story:
                return StoryStudy()
            case StudyAgent.Move:
                return MoveStudy()
            case StudyAgent.Event:
                return EventStudy()
            case StudyAgent.Memory:
                return MemoryStudy()
            case StudyAgent.Draft:
                return DraftStudy()
            case StudyAgent.Stage:
                return StageStudy()
            case StudyAgent.Vignette:
                return VignetteStudy()
            case StudyAgent.Needs:
                return NeedsStudy()
            case StudyAgent.Triage:
                return TriageStudy()
