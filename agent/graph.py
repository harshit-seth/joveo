from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes
from .schemas import ScoutState


def build_graph():
    g = StateGraph(ScoutState)
    for name in ("check_clarity", "clarify", "make_plan", "fetch", "broaden",
                 "tag_batch", "check_target", "analyse", "write_brief"):
        g.add_node(name, getattr(nodes, name))
    g.add_edge(START, "check_clarity")
    g.add_conditional_edges("check_clarity", lambda s: "clarify" if s["questions"] else "make_plan",
                            ["clarify", "make_plan"])
    g.add_edge("clarify", "make_plan")
    g.add_edge("make_plan", "fetch")
    g.add_conditional_edges("fetch", nodes.dispatch_batches, ["tag_batch", "check_target"])
    g.add_edge("broaden", "fetch")
    g.add_edge("tag_batch", "check_target")
    g.add_conditional_edges("check_target", nodes.enough, ["broaden", "analyse"])
    g.add_edge("analyse", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=MemorySaver())
