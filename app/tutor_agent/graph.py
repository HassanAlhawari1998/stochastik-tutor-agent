from __future__ import annotations

from .nodes import (
    make_act_node,
    make_assess_node,
    make_context_node,
    make_memory_update_node,
    make_observe_node,
    make_plan_node,
    reflect_node,
    route_node,
)
from .safety import safety_node
from .state import TutorGraphState
from .stores import MemoryStore, RetrievalStore, TaskStore


def build_graph(
    model,
    task_store: TaskStore,
    retrieval_store: RetrievalStore,
    memory_store: MemoryStore,
):
    from langgraph.graph import END, START, StateGraph

    def _debug_collector(node_fn, key: str):
        def wrapper(state):
            result = node_fn(state)
            if key in result:
                result["debug"] = {**state.get("debug", {}), key: result[key]}
            return result
        return wrapper

    graph = StateGraph(TutorGraphState)

    graph.add_node("observe",_debug_collector(make_observe_node(model, memory_store), "observation"))
    graph.add_node("route",_debug_collector(route_node, "route"))
    graph.add_node("context",make_context_node(task_store, retrieval_store, model, memory_store))
    graph.add_node("assess",_debug_collector(make_assess_node(model, memory_store), "assessment"))
    graph.add_node("plan",_debug_collector(make_plan_node(model, memory_store), "plan"))
    graph.add_node("act",make_act_node(model, memory_store))
    graph.add_node("safety_check", lambda state: safety_node(state, model=model))
    graph.add_node("reflect",reflect_node)
    graph.add_node("memory_update", make_memory_update_node(memory_store))

    graph.add_edge(START, "observe")
    graph.add_edge("observe", "route")
    graph.add_edge("route", "context")
    graph.add_edge("context", "assess")
    graph.add_edge("assess", "plan")
    graph.add_edge("plan", "act")
    graph.add_edge("act", "safety_check")
    graph.add_edge("safety_check", "reflect")
    graph.add_edge("reflect", "memory_update")
    graph.add_edge("memory_update", END)

    return graph.compile()
