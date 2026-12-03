"""Tests for the source-agnostic engine: sources/roles, verified hypotheses with a
state, per-hypothesis graphs, filters, persistence and the ROS-only legacy mode.

They use real Chroma + BM25 with deterministic fake embeddings (no model download,
no ROS, no Ollama). Skipped when the LangChain stack is not installed.
"""
import json
import os
import sys
import types

import pytest

pytest.importorskip("langchain_chroma")
pytest.importorskip("langchain_community")
pytest.importorskip("rank_bm25")
pytest.importorskip("networkx")

# pyvis is only needed to export the HTML graph; stub it when missing.
try:
    import pyvis  # noqa: F401
except ImportError:  # pragma: no cover
    stub = types.ModuleType("pyvis")
    stub_net = types.ModuleType("pyvis.network")
    stub_net.Network = object
    sys.modules.update({"pyvis": stub, "pyvis.network": stub_net})

from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "graph_rag_ros"))
import graph_rag_ros as g  # noqa: E402,I100
from graph_rag_ros import (  # noqa: E402,I100
    HYPOTHESES, LOGS, RAGServer, SourceConfig, load_config_file)

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")
BITS = [LOGS, HYPOTHESES]


def make(tmp_path, **kw):
    return RAGServer(chroma_path=str(tmp_path / "chroma"),
                     embeddings=DeterministicFakeEmbedding(size=32), **kw)


GRAPH = {"edges": [{"source": "laser_front", "target": "amcl", "relation": "FEEDS_SCANS_TO"},
                   {"source": "amcl", "target": "map_server", "relation": "DEPENDS_ON"}]}


@pytest.fixture
def rag(tmp_path):
    r = make(tmp_path)
    r.store_document("Planner reported zebra timeout", {
        "node_name": "planner_server", "node_function": "plan", "log_level": "ERROR"})
    r.store_hypothesis("quokka interference corrupted the scans", hypothesis_id="H1",
                       about_nodes=["laser_front", "amcl"], graph=GRAPH,
                       state="accepted_by_simulation",
                       check="simulation 12 reproduced the pose jump", probability=0.98)
    r.store_hypothesis("lemur pushed the robot sideways", hypothesis_id="H2",
                       about_nodes=["mira"], state="discarded_by_evidence",
                       check="no lateral jolt in the IMU")
    return r


# --------------------------------------------------------------------------- #
# Collections, states and context
# --------------------------------------------------------------------------- #
def test_collections_are_separate(rag):
    logs = json.loads(rag.retrieve_documents("zebra quokka", k=8, collection=LOGS))
    hyps = json.loads(rag.retrieve_documents("zebra quokka", k=8, collection=HYPOTHESES))
    assert all("quokka" not in r["content"] for r in logs["results"])
    assert any("zebra" in r["content"] for r in logs["results"])
    assert all("zebra" not in r["content"] for r in hyps["results"])
    assert {r["hypothesis_id"] for r in hyps["results"]} >= {"H1"}


def test_state_is_in_the_indexed_text_and_metadata(rag):
    hyps = json.loads(rag.retrieve_documents("lemur", k=8, collection=HYPOTHESES))
    h2 = next(r for r in hyps["results"] if r["hypothesis_id"] == "H2")
    assert h2["state"] == "discarded_by_evidence"
    assert "DISCARDED by the observed evidence" in h2["content"]   # flat RAG sees it too


def test_default_context_is_unchanged_and_has_no_sections(rag):
    ctx = rag.retrieve_with_graph_context("zebra timeout")
    assert "===" not in ctx and "quokka" not in ctx


def test_context_sections_states_and_graph_toggle(rag):
    off = rag.retrieve_with_graph_context("zebra quokka lemur", collections=BITS)
    on = rag.retrieve_with_graph_context("zebra quokka lemur", collections=BITS,
                                         use_hypothesis_graphs=True)
    for ctx in (off, on):
        assert "=== OBSERVED EVIDENCE" in ctx and "=== HYPOTHESES / SIMULATIONS" in ctx
        assert ctx.index("OBSERVED EVIDENCE") < ctx.index("HYPOTHESES / SIMULATIONS")
        assert "state: ACCEPTED by simulation | about: laser_front, amcl | p=0.98]" in ctx
        assert "state: DISCARDED by the observed evidence" in ctx
        assert "[Deciding check]: simulation 12 reproduced the pose jump" in ctx
        assert "unverified" not in ctx.lower()
        # accepted hypotheses are listed before discarded ones
        assert ctx.index("Hypothesis H1") < ctx.index("Hypothesis H2")
    assert "Hypothesized graph" not in off
    assert ("[Hypothesized graph H1 (state: ACCEPTED by simulation)]: "
            "laser_front -[FEEDS_SCANS_TO]-> amcl (not in ontology)") in on
    assert "amcl -[DEPENDS_ON]-> map_server (already in ontology)" in on
    only_h = rag.retrieve_with_graph_context("quokka", collections=[HYPOTHESES])
    assert "OBSERVED EVIDENCE" not in only_h and "quokka" in only_h


def test_empty_hypotheses_source_keeps_the_ros_only_output(tmp_path):
    r = make(tmp_path)
    r.store_document("Planner reported zebra timeout", {"node_name": "planner_server"})
    assert (r.retrieve_with_graph_context("zebra", collections=BITS)
            == r.retrieve_with_graph_context("zebra"))


def test_state_validation(tmp_path):
    r = make(tmp_path)
    assert r.store_hypothesis("a", hypothesis_id="A", state="maybe") is None        # unknown
    assert r.store_hypothesis("b", hypothesis_id="B", probability=1.5) is None       # range
    assert r.store_hypothesis("c", hypothesis_id="C") == "C"                         # no state
    assert r.hypotheses["C"]["state"] == "unspecified"
    assert "A" not in r.hypotheses and "B" not in r.hypotheses
    ctx = r.retrieve_with_graph_context("c", collections=[HYPOTHESES])
    assert "state: state not specified" in ctx


def test_state_filter(rag):
    flt = {HYPOTHESES: {"state": ["discarded_by_evidence"]}}
    ctx = rag.retrieve_with_graph_context("quokka lemur", collections=[HYPOTHESES], filters=flt)
    assert "Hypothesis H2" in ctx and "Hypothesis H1" not in ctx
    flat = json.loads(rag.retrieve_documents_multi("quokka lemur", k=8, collections=[HYPOTHESES],
                                                   filters={HYPOTHESES: {"state": "accepted_by_simulation"}}))
    assert {r["hypothesis_id"] for r in flat["results"]} == {"H1"}


def test_custom_state_vocabulary(tmp_path):
    r = make(tmp_path, hypothesis_states={"not_testable": {"trust": "open", "label": "NOT TESTABLE"}})
    assert r.store_hypothesis("x", hypothesis_id="X", state="not_testable") == "X"
    assert r.store_hypothesis("y", hypothesis_id="Y", state="accepted") is None     # not in vocab
    with pytest.raises(ValueError):
        make(tmp_path / "bad", hypothesis_states={"s": {"trust": "bogus"}})


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #
@pytest.fixture
def prompts(monkeypatch):
    seen = {}

    class FakeLLM:
        def __init__(self, model):
            pass

        def invoke(self, prompt):
            seen["p"] = prompt
            return types.SimpleNamespace(content="ok")

    monkeypatch.setattr(g, "ChatOllama", FakeLLM)
    return seen


def test_explain_prompt_adapts_to_the_context(rag, prompts):
    rag.system_description = "a service robot"
    ctx = rag.retrieve_with_graph_context("zebra quokka lemur", collections=BITS)
    rag.refine_retrieved_response(ctx, "why?", mode="explain")
    p = prompts["p"]
    assert "explanation engine of a service robot" in p
    assert "already verified before reaching you" in p
    assert "'DISCARDED by the observed evidence': ruled out: NEVER present it as the cause" in p
    assert "'ACCEPTED by simulation': verified as valid" in p
    # no hypotheses in the context => no hypothesis rules at all
    rag.refine_retrieved_response(rag.retrieve_with_graph_context("zebra"), "why?", mode="explain")
    assert "hypotheses" not in prompts["p"].lower() and "state" not in prompts["p"].lower()


def test_diagnosis_prompt_is_the_original(rag, prompts):
    rag.refine_retrieved_response("CTX", "Q")
    assert prompts["p"] == (
        "You are the cognitive diagnostic engine of an autonomous robot running ROS2.\n"
        "Your goal is to output a high-fidelity, explainable root-cause diagnosis based on the operator query.\n"
        "Analyze the structural dependency constraints from the Ontology to trace cascading faults.\n\n"
        "RECOVERED TOPOLOGICAL CONTEXT AND LOG HISTORY:\nCTX\n\n"
        "OPERATOR QUERY / INCIDENT REPORT: Q\n\n"
        "EXPLAINABLE DIAGNOSIS (Be technical, direct, and leverage architectural dependencies):")


# --------------------------------------------------------------------------- #
# Graphs
# --------------------------------------------------------------------------- #
def test_hypothesis_graph_does_not_touch_dependency_traversals(tmp_path):
    r = make(tmp_path)
    before = (r._dependency_ancestors("amcl"), r._dependency_descendants("amcl", closure=True))
    r.store_hypothesis("x", hypothesis_id="H2", about_nodes=["amcl"], state="accepted",
                       graph={"edges": [["mira", "amcl", "DEPENDS_ON"], ["amcl", "zzz", "DEPENDS_ON"]]})
    assert before == (r._dependency_ancestors("amcl"), r._dependency_descendants("amcl", closure=True))
    assert r.graph_rag.has_edge("Hypothesis::H2", "amcl")


def test_closure_order_is_deterministic(tmp_path):
    d = make(tmp_path)._dependency_descendants("bt_executor", closure=True)
    assert d == sorted(d) and len(d) > 3


def test_invalid_graph_is_rejected_without_side_effects(rag):
    n = len(rag.indexes[HYPOTHESES].documents)
    assert rag.store_hypothesis("bad", hypothesis_id="HB", state="accepted",
                                graph={"edges": [{"source": "a"}]}) is None
    assert rag.store_hypothesis("   ") is None
    assert len(rag.indexes[HYPOTHESES].documents) == n and "HB" not in rag.hypotheses


# --------------------------------------------------------------------------- #
# Persistence / replace / loading
# --------------------------------------------------------------------------- #
def test_persistence_after_restart(tmp_path):
    r = make(tmp_path)
    r.store_document("Planner reported zebra timeout", {"node_name": "planner_server"})
    r.store_hypothesis("quokka interference corrupted the scans", hypothesis_id="H1",
                       about_nodes=["amcl"], graph=GRAPH, state="accepted",
                       check="bag replay", probability=0.5)
    r2 = make(tmp_path)           # same directory: a restart
    assert r2.ensemble_retriever is not None            # BM25 rebuilt from Chroma
    h = r2.hypotheses["H1"]
    assert (h["state"], h["check"], h["probability"]) == ("accepted", "bag replay", 0.5)
    assert r2.hypothesis_graphs["H1"].has_edge("laser_front", "amcl")
    assert r2.graph_rag.has_edge("Hypothesis::H1", "amcl")
    out = r2.retrieve_with_graph_context("zebra quokka", collections=BITS, use_hypothesis_graphs=True)
    assert "zebra" in out and "state: ACCEPTED" in out and "FEEDS_SCANS_TO" in out


def test_replace_semantics(rag):
    rag.store_hypothesis("lemur replaced the old idea", hypothesis_id="H1",
                         about_nodes=["amcl"], state="discarded_by_simulation")
    ctx = rag.retrieve_with_graph_context("quokka lemur", collections=[HYPOTHESES],
                                          use_hypothesis_graphs=True)
    assert "replaced the old idea" in ctx and "quokka" not in ctx
    assert "state: DISCARDED by simulation" in ctx
    assert "H1" not in rag.hypothesis_graphs            # re-stored without graph


def test_load_hypotheses_directory_is_idempotent(tmp_path):
    r = make(tmp_path)
    d = os.path.join(EXAMPLES, "hypotheses")
    assert r.load_hypotheses_from_directory(d) == 2
    n = len(r.indexes[HYPOTHESES].documents)
    assert r.load_hypotheses_from_directory(d) == 2
    assert len(r.indexes[HYPOTHESES].documents) == n
    assert r.hypotheses["H_laser_dropout"]["state"] == "accepted_by_simulation"
    assert "H_laser_dropout" in r.hypothesis_graphs
    assert r.hypotheses["sim_greeting_policy"]["state"] == "unspecified"


def test_multi_retrieval_tags_collection(rag):
    res = json.loads(rag.retrieve_documents_multi("zebra quokka", k=8, collections=BITS))
    assert {r["collection"] for r in res["results"]} == {LOGS, HYPOTHESES}


# --------------------------------------------------------------------------- #
# Generic, non-ROS sources
# --------------------------------------------------------------------------- #
PEOPLE = [SourceConfig("people", role="reference", graph="none",
                       text_template="Person {name} (room {room}): {text}")]


def test_non_ros_source_without_graph_or_ontology(tmp_path):
    r = make(tmp_path, sources=PEOPLE, ontology="none", system_description="a care robot")
    assert r.graph_rag.number_of_nodes() == 0 and r.store_document("x") is False   # no evidence source
    assert r.store_record("people", "Likes to be greeted in the morning",
                          {"name": "Paquita", "room": 12})
    assert r.graph_rag.number_of_nodes() == 0           # no graph adapter => nothing added
    ctx = r.retrieve_with_graph_context("greeted", collections=["people"])
    assert "=== REFERENCE KNOWLEDGE (people; background, not observations of this event) ===" in ctx
    assert "Person Paquita (room 12): Likes to be greeted" in ctx
    assert "name=Paquita" in ctx and "Ontology" not in ctx


def test_source_roles_mix_without_ros(tmp_path):
    srcs = PEOPLE + [SourceConfig("events", role="evidence"),
                     SourceConfig("hyp", role="hypothesis", collection="hyp_notes")]
    r = make(tmp_path, sources=srcs, ontology="none")
    r.store_record("events", "Paquita was greeted at 09:00")
    r.store_record("people", "Paquita likes greetings", {"name": "Paquita", "room": 1})
    assert r.store_hypothesis("The agent greets people it has not seen for 30 minutes",
                              hypothesis_id="P1", state="accepted", source="hyp")
    ctx = r.retrieve_with_graph_context("Paquita greeted", collections=["events", "people", "hyp"])
    assert ctx.count("===") == 6                         # three labelled sections
    assert "state: ACCEPTED" in ctx
    assert r.store_hypothesis("z", hypothesis_id="Z", state="accepted", source="people") is None


def test_load_csv_and_json_records_idempotently(tmp_path):
    d = tmp_path / "people"
    d.mkdir()
    (d / "p.csv").write_text("name,room,text\nPaquita,12,Likes mornings\nLuis,3,Uses a walker\n")
    (d / "q.json").write_text(json.dumps({"name": "Ana", "room": 7, "diet": "vegetarian"}))
    r = make(tmp_path, sources=PEOPLE, ontology="none")
    assert r.load_directory("people", str(d)) == 3
    n = len(r.indexes["people"].documents)
    assert r.load_directory("people", str(d)) == 3 and len(r.indexes["people"].documents) == n
    ctx = r.retrieve_with_graph_context("vegetarian walker", k=8, collections=["people"])
    assert "Uses a walker" in ctx and "diet: vegetarian" in ctx   # no 'text' => all fields


def test_config_file_and_ontology_from_dict(tmp_path):
    cfg = load_config_file(os.path.join(EXAMPLES, "people_assistant.yaml"))
    ont = {"root": "Care", "components": ["Nursing"], "nodes": {"agent": "Nursing", "tts": "Nursing"},
           "dependencies": [["agent", "tts"]]}
    r = make(tmp_path, sources=cfg["sources"], hypothesis_states=cfg.get("hypothesis_states"),
             ontology=ont)
    assert r.graph_root == "Care" and r.graph_rag.has_edge("Care", "Nursing")
    assert r._dependency_ancestors("tts") == [("agent", 1)]
    assert set(r.sources) >= {"people", "events", "hypotheses"}
    assert r.store_hypothesis("x", hypothesis_id="X", state="not_testable") == "X"


def test_invalid_source_declarations_fail_early(tmp_path):
    for bad in ([{"name": "a", "role": "nope"}], [{"name": "a", "graph": "x"}],
                [{"name": "a", "colour": "red"}], [{"name": "ab"}],
                [{"name": "dup"}, {"name": "dup"}], []):
        with pytest.raises(ValueError):
            make(tmp_path / "c", sources=bad)
