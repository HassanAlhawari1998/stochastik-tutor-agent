__all__ = ["TutorAgent"]


def __getattr__(name: str):
    if name == "TutorAgent":
        from .agent import TutorAgent

        return TutorAgent
    raise AttributeError(name)
