"""Compiler invariants exercised on typed inputs with no service substitutes."""
from __future__ import annotations

import sqlite3
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from pm.context_render.budget import RequiredContextTooLarge
from pm.context_render.compiler import (
    BuildSnapshot, BuiltPrompt, Candidate, ContinuationState, Detail, ExecutionBinding,
    ExpansionDirection, GraphEdge, GraphExpansion, Interleave, MessageNode, OracleKind, OracleSpec, PreparedView,
    PresentationStyle, PromptCompiler, PromptInputs, ReplayCoverageError, ResolvedSpec,
    SelectionParameters, SourcePolicy, TaskContract,
)
from pm.context_render.compiler.contracts import Comparison, FieldTest, Predicate, PredicateField
from pm.context_render.compiler.contracts import CitationPriorPolicy, ConditionFlag, ExplorationPolicy, MmrPolicy, OntologyExpansion, PoolRanking
from pm.context_render.compiler.ranking import CitationObservation, capture_citation_prior
from pm.context_render.compiler_trace import SavedBuild, TraceStore, encode_built, request_identity
from pm.context_render.provenance import CodeSite, RuleReturn
from pm.context_render.prompt import RenderSettings
from pm.context_render.turns import Content, Media, MediaKind, Role, Text, Turn
from pm.llm.generation import GenerationSettings
from pm.context_render.compiler.specification import ParameterOverride, SpecificationLoader


class CompilerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = TaskContract(prompt_id="classification", contract_version="1",
            required_sources=("input",), optional_sources=("memory",), citation_fields=("sources", "claims"))
        self.spec = ResolvedSpec(prompt_id="classification", contract_version="1", layout=("input", "memory"))
        self.binding = ExecutionBinding(endpoint_id="local", model_profile="v1", bundle_id="base",
            render_settings=RenderSettings(context_window=32000, reserved_output_tokens=4096, input_fraction=.8),
            generation=GenerationSettings())
        self.stimulus = Candidate(key="current", source="input", required=True, record_id=51,
            turn=Turn(Role.User, Content((Text("Who won?"), Media(MediaKind.Image, "image/png", data=b"\xff")))),
            cite_fields=("sources",))
        self.claim = Candidate(key="older", source="memory", claim_id="c3", cite_fields=("claims",), label="Report",
            turn=Turn(Role.User, "She did <not> win."), dependencies=("current",))
        self.snapshot = BuildSnapshot(invocation_id="i", phase="intake", state_revision=3, scope="ghost-A",
            candidates=(self.stimulus, self.claim), query="Did she win?")

    def test_trace_batch_is_atomic_and_keeps_source_and_identity_indexes(self) -> None:
        stimulus = Candidate(key="current", source="input", required=True, record_id=51,
            identity_source_ids=(51, 52, 52), turn=Turn(Role.User, "Who won?"))
        snapshot = BuildSnapshot(invocation_id="trace", phase="intake", state_revision=3, scope="ghost-A",
            candidates=(stimulus, self.claim), query="Did she win?")
        plan = PromptCompiler().compile(self.contract, self.spec, self.binding)
        prepared = PromptInputs().capture(plan, snapshot)
        built = plan.build(snapshot, prepared)
        wire = encode_built(built)
        build = SavedBuild(plan=plan, snapshot=snapshot, prepared=prepared, built=built, wire=wire,
                           request_hash=request_identity(self.binding.model_profile, wire))
        with TemporaryDirectory() as directory:
            trace = TraceStore(Path(directory) / "ghost.db")
            site = CodeSite.definition(encode_built)
            trace.observed_rules = tuple(RuleReturn(site=site, category="render_field", text=f"row {i}",
                caller=None, source_digest="test") for i in range(410))
            with closing(trace.connect()) as db, db:
                db.execute("""CREATE TRIGGER reject_index BEFORE INSERT ON compiler_record_uses
                              BEGIN SELECT RAISE(ABORT, 'rejected record index'); END""")
            with self.assertRaisesRegex(sqlite3.IntegrityError, "rejected record index"):
                trace.save(build)
            with closing(trace.connect()) as db, db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM compiler_blobs").fetchone(), (0,))
                self.assertEqual(db.execute("SELECT COUNT(*) FROM compiler_render_observations").fetchone(), (0,))
                db.execute("DROP TRIGGER reject_index")
            trace.save(build)
            trace.save(build)
            self.assertEqual(trace.load(built.build_id), build)
            with closing(trace.connect()) as db:
                self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(db.execute("SELECT COUNT(*) FROM compiler_render_observations").fetchone(), (2,))
                self.assertEqual(db.execute("SELECT COUNT(*) FROM compiler_rule_returns").fetchone(), (410,))
                self.assertEqual(db.execute("SELECT COUNT(*) FROM compiler_source_versions").fetchone(),
                                 (len(trace.source_files),))
                rows = db.execute("SELECT record_id,candidate,included FROM compiler_record_uses ORDER BY record_id")
                self.assertEqual(rows.fetchall(), [(51, "current", 1), (52, "current", 1)])

    def test_equal_display_text_retains_distinct_source_coordinates(self) -> None:
        repeated = Turn(Role.User, "🙂 " + "b" * 64)
        first = Candidate(key="first", source="memory", record_id=75, required=True, turn=repeated)
        second = Candidate(key="second", source="memory", record_id=76, required=True, turn=repeated)
        snapshot = self.snapshot.model_copy(update={"candidates": (self.stimulus, first, second)})  # pm-lint: allow PM005 -- freeze a regression input with repeated text in two distinct candidates
        plan = PromptCompiler().compile(self.contract, self.spec, self.binding)
        built = plan.build(snapshot, PromptInputs().capture(plan, snapshot))
        spans = [span for span in built.spans if span.keys in (("first",), ("second",)) and span.rule == "print_view"]
        self.assertEqual([span.keys for span in spans], [("first",), ("second",)])
        self.assertNotEqual(spans[0].message, spans[1].message)
        for span in spans:
            message = built.rendered.turns[span.message].content.text
            self.assertEqual(message[span.start:span.end], repeated.content.text)

    def test_seeded_exploration_measures_final_exposure_after_packing(self) -> None:
        rows = [self.stimulus]
        for key, importance in (("retain",5), ("ordinary",4), ("other",3), ("too-big",2), ("capped",1)):
            body = "long evidence " * 18000 if key == "too-big" else key
            rows.append(Candidate(key=key, source="memory", salience=importance, turn=Turn(Role.User,body)))
        rows.append(Candidate(key="denied", source="memory", salience=99, record_type="private", turn=Turn(Role.User,"secret")))
        predicate = Predicate(kind="not", children=(Predicate(kind="test",
            test=FieldTest(field=PredicateField.RecordType, op=Comparison.Eq, value="private")),))
        policy = SourcePolicy(source="memory", cap=2, predicate=predicate, ranking=PoolRanking(salience_weight=1, candidate_cap=4),
                              order="selection", explore=ExplorationPolicy(seed=5, keep_top=1, frame_cap=3))
        spec = ResolvedSpec(prompt_id="classification", contract_version="1", layout=self.spec.layout, sources=(policy,))
        with self.assertRaisesRegex(ValueError,"offline experiment"):
            PromptCompiler().compile(self.contract,spec,self.binding)
        binding = self.binding.model_copy(update={"offline_experiment":True})  # pm-lint: allow PM005 -- explicitly authorize one offline experiment
        plan = PromptCompiler().compile(self.contract,spec,binding)
        snapshot = self.snapshot.model_copy(update={"candidates":tuple(rows)})  # pm-lint: allow PM005 -- closed authorized universe for this scenario
        prepared = PromptInputs().capture(plan,snapshot)
        fitted = plan.build(snapshot,prepared)
        self.assertEqual(fitted,plan.build(snapshot,prepared))
        receipt = fitted.semantic.exploration
        assert receipt is not None
        self.assertEqual(receipt.frame,("ordinary","other","too-big"))
        self.assertEqual(receipt.drawn,"too-big")
        self.assertEqual(fitted.presentation.displayed_keys,("current","retain","ordinary"))
        exposures = {row.key:row.probability for row in receipt.exposures}
        self.assertEqual(exposures["current"],1)
        self.assertEqual(exposures["retain"],1)
        self.assertEqual(exposures["ordinary"],2/3)
        self.assertEqual(exposures["other"],1/3)
        for key in ("too-big","capped","denied"):
            self.assertEqual(exposures[key],0)

    def test_mmr_compares_admitted_vectors_and_honors_bundle_and_quota(self) -> None:
        from pm.memory.reconsolidation.cluster_artifact import ClusterMember, ClusterWindow
        rows = [self.stimulus]
        members: list[ClusterMember] = []
        for key, importance, vector in (("oversized",5,(0.,1.)),("first",4,(1.,0.)),("duplicate",3,(1.,0.)),("novel",2,(0.,1.))):
            body = "long evidence " * 18000 if key == "oversized" else key
            rows.append(Candidate(key=key, source="memory", salience=importance, dependencies=("current",), turn=Turn(Role.User,body)))
            members.append(ClusterMember(key=key, revision="1", embedding=vector, token_count=12, session=0))
        policy = SourcePolicy(source="memory",cap=2, order="selection", diversity=MmrPolicy(similarity_profile="fixture/v1",relevance_weight=0.2))
        spec = ResolvedSpec(prompt_id="classification",contract_version="1",layout=self.spec.layout,sources=(policy,))
        window = ClusterWindow(members=tuple(members),scope=self.snapshot.scope,frontier="tick:3",embedding_profile="fixture/v1",
                               neighbor_window=0,max_events=8)
        snapshot = self.snapshot.model_copy(update={"candidates":tuple(rows),"cluster_windows":(window,),"frontier":"tick:3"})  # pm-lint: allow PM005 -- frozen vector inputs
        plan = PromptCompiler().compile(self.contract,spec,self.binding)
        fitted = plan.build(snapshot,PromptInputs().capture(plan,snapshot))
        self.assertEqual(fitted.presentation.displayed_keys,("current","first","novel"))
        decisions = {row.key:row for row in fitted.decisions}
        score = decisions["duplicate"].mmr
        assert score is not None
        self.assertEqual(score.nearest_selected_key,"first")
        self.assertEqual(score.redundancy,1)
        self.assertEqual(decisions["duplicate"].reason,"source cap: memory")
        missing = snapshot.model_copy(update={"cluster_windows":()})  # pm-lint: allow PM005 -- absent recorded vectors
        with self.assertRaisesRegex(ReplayCoverageError,"missing vectors"):
            plan.build(missing,PromptInputs().capture(plan,missing))

    def test_citation_prior_is_built_from_distinct_accepted_exposures_and_scoped(self) -> None:
        base = PromptCompiler().compile(self.contract,self.spec,self.binding)
        previous = base.build(self.snapshot,PromptInputs().capture(base,self.snapshot))
        observation = CitationObservation.from_accepted_output(self.snapshot,previous,frozenset(("older",)))
        with self.assertRaisesRegex(ValueError,"current invocation"):
            capture_citation_prior(self.snapshot,self.contract,self.binding,"v1",(observation,))
        snapshot = self.snapshot.model_copy(update={"invocation_id":"later"})  # pm-lint: allow PM005 -- different invocation in the same scope
        prior = capture_citation_prior(snapshot,self.contract,self.binding,"v1",(observation,))
        enriched = snapshot.model_copy(update={"citation_priors":(prior,)})  # pm-lint: allow PM005 -- inject frozen counts into authorized snapshot
        policy = SourcePolicy(source="memory",ranking=PoolRanking(citation_prior=CitationPriorPolicy(revision="v1",weight=3)))
        spec = ResolvedSpec(prompt_id="classification",contract_version="1",layout=self.spec.layout,sources=(policy,))
        plan = PromptCompiler().compile(self.contract,spec,self.binding)
        receipt = plan.build(enriched,PromptInputs().capture(plan,enriched)).decisions[1]
        assert receipt.citation_prior is not None
        self.assertEqual(receipt.citation_prior.exposures,1)
        self.assertEqual(receipt.citation_prior.cited_exposures,1)
        self.assertEqual(receipt.score,2)
        other = enriched.model_copy(update={"scope":"another ghost"})  # pm-lint: allow PM005 -- replay the same counts under an incompatible scope
        with self.assertRaisesRegex(ReplayCoverageError,"citation prior"):
            plan.build(other,PromptInputs().capture(plan,other))

    def test_authored_rank_diversity_and_exposure_policy(self) -> None:
        fixtures = Path(__file__).with_name("fixtures")
        experiment = ResolvedSpec.load(fixtures / "compiler_authored_experiment.yaml").sources[0]
        self.assertEqual(experiment.cluster_cap,2)
        self.assertEqual(experiment.explore,ExplorationPolicy(keep_top=1,frame_cap=3,seed=7))
        assert experiment.ranking is not None
        self.assertEqual(experiment.ranking.citation_prior,CitationPriorPolicy(revision="reviewed-v1",weight=0.25))
        mmr = ResolvedSpec.load(fixtures / "compiler_authored_mmr.yaml").sources[0].diversity
        self.assertEqual(mmr,MmrPolicy(similarity_profile="frozen-dialogue-v1",relevance_weight=0.7))

    def test_binary_round_trip_replay_fields_and_frozen_prefix(self) -> None:
        plan = PromptCompiler().compile(self.contract, self.spec, self.binding)
        prepared = PromptInputs().capture(plan, self.snapshot)
        first = plan.build(self.snapshot, prepared)
        snapshot_copy = BuildSnapshot.model_validate_json(self.snapshot.model_dump_json())  # pm-lint: allow PM007 -- replay archive serialization
        self.assertEqual(first, plan.build(snapshot_copy, prepared))
        self.assertEqual(first, BuiltPrompt.model_validate_json(first.model_dump_json()))  # pm-lint: allow PM007 -- archive binary turn round trip
        self.assertEqual(first.citations.record_ids("sources"), (51,))
        self.assertEqual(first.citations.claim_ids("sources"), ())
        self.assertEqual(first.citations.claim_ids("claims"), ("c3",))
        retry = plan.build(self.snapshot, prepared, ContinuationState(parent_build_id=first.build_id,
            appended=(Turn(Role.User, "Return one classification."),)))
        self.assertEqual(retry.rendered.turns[:-1], first.rendered.turns)
        self.assertEqual(retry.citations, first.citations)
        self.assertNotEqual(first.build_id, retry.build_id)

    def test_reselection_keeps_authority_and_required_evidence(self) -> None:
        base = PromptCompiler().compile(self.contract, self.spec, self.binding)
        prepared = PromptInputs().capture(base, self.snapshot)
        alternate = ResolvedSpec(prompt_id="classification", contract_version="1", layout=("input", "memory"),
                                 params=SelectionParameters(candidate_cap=0))
        plan = PromptCompiler().compile(self.contract, alternate, self.binding)
        result = plan.build(self.snapshot, prepared)
        self.assertEqual(result.citations.record_ids("sources"), (51,))
        self.assertEqual(result.citations.claim_ids("claims"), ())
        self.assertEqual(result.decisions[1].reason, "candidate cap")
        altered = BuildSnapshot(invocation_id="i", phase="intake", state_revision=4, scope="ghost-A",
                                candidates=(self.stimulus, self.claim), query=self.snapshot.query)
        with self.assertRaises(ReplayCoverageError):
            plan.build(altered, prepared)
        with self.assertRaisesRegex(ValueError, "every declared source"):
            base.build_parts(self.snapshot, prepared).finish((MessageNode(source="input"),))

    def test_missing_required_and_unfit_mandatory_are_explicit_failures(self) -> None:
        limits = RenderSettings(context_window=32000, input_fraction=.8, reserved_output_tokens=31850,
                                correction_tokens=0)
        binding = ExecutionBinding(endpoint_id="local", model_profile="test", bundle_id="base",
                                   render_settings=limits, generation=GenerationSettings())
        plan = PromptCompiler().compile(self.contract, self.spec, binding)
        prepared = PromptInputs().capture(plan, self.snapshot)
        with self.assertRaisesRegex(RequiredContextTooLarge, "mandatory inputs"):
            plan.build(self.snapshot, prepared)
        missing = BuildSnapshot(invocation_id="i", phase="intake", state_revision=3, scope="ghost-A",
                                candidates=())
        with self.assertRaisesRegex(ValueError, "mandatory source"):
            PromptInputs().capture(plan, missing)

    def test_detail_reduction_keeps_only_the_supported_grant(self) -> None:
        view = PreparedView(detail=Detail.Title, turn=Turn(Role.User,"Match report"),
                            preserved_fields=("subject",), cite_fields=(), artifact_id="title-v1")
        long_claim = Candidate(key="c", source="memory", turn=Turn(Role.User, "An event. " * 12000),
                               label="A <report>", views=(view,), claim_id="C", cite_fields=("claims",),
                               protected_fields=("subject",))
        snapshot = BuildSnapshot(invocation_id="i", phase="intake", state_revision=1, scope="g",
                                 candidates=(self.stimulus, long_claim))
        spec = ResolvedSpec(prompt_id="classification", contract_version="1", layout=("input","memory"),
                            params=SelectionParameters(presentation=PresentationStyle.Xml))
        plan = PromptCompiler().compile(self.contract, spec, self.binding)
        built = plan.build(snapshot, PromptInputs().capture(plan, snapshot))
        self.assertEqual(built.decisions[1].detail, Detail.Title)
        self.assertEqual(built.citations.claim_ids("claims"), ())
        self.assertIn('label="A &lt;report&gt;"', built.rendered.raw_text)

    def test_graph_eligibility_checked_for_each_neighbor(self) -> None:
        unrelated = Candidate(key="other",source="memory",turn=Turn(Role.User,"A different event."))
        snapshot = BuildSnapshot(invocation_id="i", phase="intake", state_revision=3, scope="g",
            candidates=(self.stimulus, self.claim, unrelated), edges=(GraphEdge(kind="addressed",head="current",tail="older"),
            GraphEdge(kind="addressed",head="older",tail="other")))
        predicate = Predicate(kind="test",test=FieldTest(field=PredicateField.ClaimId,op=Comparison.Exists))
        spec = ResolvedSpec(prompt_id="classification",contract_version="1",layout=("memory","input"),
            sources=(SourcePolicy(source="memory",predicate=predicate),), expansions=(GraphExpansion(
                seed_sources=("input",), target_source="memory", edge_kinds=("addressed",), direction=ExpansionDirection.Outgoing,
                hops=2),))
        plan = PromptCompiler().compile(self.contract,spec,self.binding)
        built = plan.build(snapshot,PromptInputs().capture(plan,snapshot))
        self.assertEqual(tuple(p.target_key for p in built.semantic.expansions), ("older",))
        self.assertEqual(built.decisions[2].reason,"source predicate")

    def test_mixed_alias_types_never_grant_each_others_fields(self) -> None:
        contract = TaskContract(prompt_id="classification",contract_version="1",required_sources=("input",),
                                optional_sources=("memory",),citation_fields=("sources","claims"),use_local_aliases=True)
        plan = PromptCompiler().compile(contract, self.spec, self.binding)
        built = plan.build(self.snapshot, PromptInputs().capture(plan, self.snapshot))
        self.assertEqual(built.citations.targets("sources")[0].display, "1")
        self.assertEqual(built.citations.targets("claims")[0].display, "c2")
        self.assertIn('claims: ["c2"]',built.rendered.raw_text)
        self.assertIn("Claim reference c2",built.rendered.raw_text)
        self.assertNotIn("c3",built.rendered.raw_text)

    def test_reselection_needing_external_assessment_rejects_missing_artifact(self) -> None:
        plan = PromptCompiler().compile(self.contract,self.spec,self.binding)
        prepared = PromptInputs().capture(plan,self.snapshot)
        oracle = OracleSpec(kind=OracleKind.Decisions,model="deployment",profile_revision="r1",
                            sources=("memory",),rubric="Is this input useful?")
        revised = ResolvedSpec(prompt_id="classification",contract_version="1",layout=("input","memory"),oracles=(oracle,))
        candidate = PromptCompiler().compile(self.contract,revised,self.binding)
        with self.assertRaisesRegex(ReplayCoverageError, "Missing recorded classifier artifact"):
            candidate.build(self.snapshot,prepared)

    def test_prepared_cluster_membership_is_bound_to_source_revision_and_scope(self) -> None:
        from pm.memory.reconsolidation.cluster_artifact import ClusterMember, ClusterWindow
        member = ClusterMember(key="older",revision="1",embedding=(0.8,0.2),token_count=12,session=0)
        window = ClusterWindow(members=(member,),scope="ghost-A",frontier="tick:3",embedding_profile="profile/v1",
                               neighbor_window=0,max_events=8)
        spec = ResolvedSpec(prompt_id="classification",contract_version="1",layout=("input","memory"),
                            sources=(SourcePolicy(source="memory",cluster_cap=1),))
        plan = PromptCompiler().compile(self.contract,spec,self.binding)
        snapshot = BuildSnapshot(invocation_id="i",phase="intake",scope="ghost-A",state_revision=3,
                                 frontier="tick:3",candidates=(self.stimulus,self.claim),cluster_windows=(window,))
        prepared = PromptInputs().capture(plan,snapshot)
        self.assertEqual(prepared.clusters[0].memberships[0].key,"older")
        self.assertEqual(plan.build(snapshot,prepared).citations.claim_ids("claims"),("c3",))
        stale = prepared.clusters[0].model_copy(update={"embedding_profile": "other-model"})  # pm-lint: allow PM005 -- change one recorded producer identity
        invalid = prepared.model_copy(update={"clusters": (stale,)})  # pm-lint: allow PM005 -- replay the altered artifact
        with self.assertRaisesRegex(ReplayCoverageError, "embedding profile"):
            plan.build(snapshot, invalid)
        moved = BuildSnapshot(invocation_id="i",phase="intake",scope="ghost-B",state_revision=3,
                              frontier="tick:3",candidates=(self.stimulus,self.claim),cluster_windows=(window,))
        with self.assertRaisesRegex(ValueError,"scope or frontier"):
            PromptInputs().capture(plan,moved)

    def test_interleave_places_fill_in_gap_preserving_protocol_order(self) -> None:
        started = datetime(2026,1,1,tzinfo=timezone.utc)
        first = Candidate(key="a",source="input",required=True,turn=Turn(Role.User,"First"),event_time=started)
        second = Candidate(key="c",source="input",required=True,turn=Turn(Role.User,"Third"),
                           event_time=started+timedelta(seconds=2))
        fill = Candidate(key="b",source="memory",turn=Turn(Role.Assistant,"Middle"),
                         event_time=started+timedelta(seconds=1))
        snapshot = BuildSnapshot(invocation_id="i",phase="p",state_revision=1,scope="s",candidates=(second,first,fill))
        spec = ResolvedSpec(prompt_id="classification",contract_version="1",layout=("input","memory"),
                            sources=(SourcePolicy(source="input",interleave=Interleave(fill_source="memory",
                                     max_fill_items=1)),))
        plan = PromptCompiler().compile(self.contract,spec,self.binding)
        built = plan.build(snapshot,PromptInputs().capture(plan,snapshot))
        self.assertEqual(built.presentation.displayed_keys,("a","b","c"))
        self.assertEqual(built.rendered.turns[1].role,Role.Assistant)

    def test_shared_prefix_is_stable_across_suffix_and_preserves_per_field_authority(self) -> None:
        plan = PromptCompiler().compile(self.contract,self.spec,self.binding)
        prepared = PromptInputs().capture(plan,self.snapshot)
        parts = plan.build_parts(self.snapshot, prepared)
        leading = (MessageNode(source="input"),)
        # An image with unknown dimensions reserves the conservative vision allowance.
        with self.assertRaises(RequiredContextTooLarge):
            parts.freeze_prefix(leading, "shared", 2048)
        shared = parts.freeze_prefix(leading, "shared", self.binding.render_settings.input_ceiling)
        first = plan.build(self.snapshot,prepared,frozen_prefix=shared)
        self.assertEqual(first.rendered.turns[:len(shared.turns)],shared.turns)
        read_only = Candidate(key="current", source="input", required=True, record_id=51,turn=self.stimulus.turn)
        snapshot = BuildSnapshot(invocation_id="different-call",phase="intake",state_revision=4,scope="ghost-A",
                                 candidates=(read_only,))
        second = plan.build(snapshot,PromptInputs().capture(plan,snapshot),frozen_prefix=shared)
        self.assertEqual(second.rendered.turns[:len(shared.turns)],shared.turns)
        self.assertEqual(second.citations.record_ids("sources"),())
        changed = BuildSnapshot(invocation_id="i",phase="intake",scope="ghost-B",state_revision=3,candidates=(read_only,))
        with self.assertRaisesRegex(ValueError,"prefix's content"):
            plan.build(changed,PromptInputs().capture(plan,changed),frozen_prefix=shared)

    def test_authored_inheritance_domains_frames_and_pinned_output(self) -> None:
        path = Path(__file__).with_name("fixtures") / "compiler_authored_local.yaml"
        loader = SpecificationLoader(overrides=(ParameterOverride(name="optional_item_cap",value=0),))
        spec = loader.load(path)
        contract = TaskContract(prompt_id="input_triage",contract_version="authoring-v2",
                                required_sources=("stimuli",),optional_sources=("dialogue",),citation_fields=())
        first = Candidate(key="input",source="stimuli",turn=Turn(Role.User,"Literally {{ source.optional_context }}."),required=True)
        optional = Candidate(key="old",source="dialogue",turn=Turn(Role.User,"An earlier question"))
        snapshot = BuildSnapshot(invocation_id="i",scope="world",phase="triage",state_revision=1,candidates=(first,optional))
        plan = PromptCompiler().compile(contract,spec,self.binding)
        prepared = PromptInputs().capture(plan,snapshot)
        built = plan.build(snapshot,prepared)
        self.assertEqual(len(plan.spec.source_layers),2)
        origins = {row.path: row.revision for row in plan.spec.authored_values}
        self.assertTrue(origins[("description",)].startswith("compiler_authored.yaml:"))
        self.assertTrue(origins[("sources", "optional_context", "rank", "inputs")].startswith("compiler_authored_local.yaml:"))
        self.assertEqual(built.rendered.turns,(Turn(Role.System,"Classify the incoming message in the current relationship."),first.turn))
        self.assertEqual(built.generation.max_tokens,512)
        self.assertEqual(built.budget.input_ceiling,4096)
        self.assertEqual(built.decisions[1].reason,"source cap: dialogue")
        with self.assertRaisesRegex(ValueError,"off the 4 step grid"):
            SpecificationLoader(overrides=(ParameterOverride(name="candidate_cap",value=9),)).load(path)
        with self.assertRaisesRegex(ValueError,"Missing deployment binding"):
            ResolvedSpec.load(path.with_name("compiler_authored.yaml"))

    def test_authored_union_reads_eligible_parents_and_closes_conditional_frame(self) -> None:
        path = Path(__file__).with_name("fixtures") / "compiler_authored_pools.yaml"
        spec = ResolvedSpec.load(path)
        contract = TaskContract(prompt_id="input_triage",contract_version="authoring-v2",required_sources=("stimuli",),
                                optional_sources=("dialogue","memory"),citation_fields=(),condition_names=("use_context",))
        target = Candidate(key="target",source="stimuli",required=True,turn=Turn(Role.User,"Who needs reassurance?"))
        member = Candidate(key="event",source="memory",membership=("dialogue",),record_type="Fact",
                           turn=Turn(Role.User,"He asked for comfort."))
        denied = Candidate(key="dream",source="memory",record_type="Dream",turn=Turn(Role.User,"Private dream"))
        snapshot = BuildSnapshot(invocation_id="i",scope="world",phase="triage",state_revision=1,candidates=(target,member,denied),
            query="reassurance",ontology=(OntologyExpansion(term_id="term:7",revision="3",anchors=("reassurance",),query_terms=("comfort",)),),
            conditions=(ConditionFlag(name="use_context",value=True),))
        plan = PromptCompiler().compile(contract,spec,self.binding)
        prepared = PromptInputs().capture(plan,snapshot)
        built = plan.build(snapshot,prepared)
        self.assertEqual(built.presentation.displayed_keys,("target","event"))
        self.assertGreater(built.decisions[1].score,0)
        self.assertEqual(built.decisions[2].reason,"outside eligible source pools")
        self.assertIn("facts",built.semantic.occurrences[1].membership)
        self.assertIsNotNone(built.semantic.frozen_prefix)
        closed = snapshot.model_copy(update={"conditions":(ConditionFlag(name="use_context",value=False),)})  # pm-lint: allow PM005 -- change one typed condition for a second capture
        other = plan.build(closed,PromptInputs().capture(plan,closed))
        self.assertEqual(other.presentation.displayed_keys,("target",))
        self.assertEqual(other.semantic.frozen_prefix,built.semantic.frozen_prefix)

    def test_authored_timeline_with_independent_ranking_and_graph_boundaries(self) -> None:
        spec = ResolvedSpec.load(Path(__file__).with_name("fixtures") / "compiler_authored_timeline.yaml")
        contract = TaskContract(prompt_id="input_triage",contract_version="authoring-v2",required_sources=("stimuli",),
                                optional_sources=("dialogue","memory"),citation_fields=())
        anchor = datetime(2026,1,1,tzinfo=timezone.utc)
        first = Candidate(key="input",source="stimuli",required=True,turn=Turn(Role.User,"Latest question"))
        utterance = Candidate(key="said",source="dialogue",turn=Turn(Role.User,"The bridge."),event_time=anchor)
        thought = Candidate(key="thought",source="memory",turn=Turn(Role.Assistant,"It was closed."),
                            event_time=anchor+timedelta(seconds=1))
        unrelated = Candidate(key="other",source="memory",turn=Turn(Role.Assistant,"Different bridge."),event_time=anchor)
        snapshot = BuildSnapshot(invocation_id="i",scope="world",phase="triage",state_revision=1,
                                 candidates=(first,thought,unrelated,utterance),query="bridge",event_anchor=anchor,
                                 edges=(GraphEdge(head="input",tail="thought",kind="evidence"),))
        plan = PromptCompiler().compile(contract,spec,self.binding)
        built = plan.build(snapshot,PromptInputs().capture(plan,snapshot))
        self.assertEqual(built.presentation.displayed_keys,("input","said","thought"))
        self.assertEqual(built.rendered.turns[-1],thought.turn)
        self.assertEqual(built.decisions[2].reason,"unreached by graph expansion")
