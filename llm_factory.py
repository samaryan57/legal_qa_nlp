"""Single place where models are loaded, so tests can swap in a stub."""


def get_llm(model: str, load_4bit: bool = False):
    from common import resolve_model
    from model import LLM
    return LLM(resolve_model(model), load_4bit=load_4bit)
