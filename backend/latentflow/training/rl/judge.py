"""A vision language model as the reward: it looks at a generated picture and gives it 0 to 10."""

from __future__ import annotations

from pathlib import Path

from latentflow.core.types import GraphNode
from latentflow.vlm import SCORING_REQUEST, open_session, parse_score


class Judge:
    def __init__(self, node: GraphNode) -> None:
        self.node = node
        self.rubric = str(node.params.get("rubric", "") or "").strip() or "Rate how good this picture is."
        self.session = None

    def score(self, picture: Path, prompt: str) -> tuple[float | None, str]:
        """(score, explanation); the score is None when the reply could not be used."""
        if self.session is None:
            self.session = open_session(self.node)
        question = f"{self.rubric}\nThe picture was generated from this prompt: \"{prompt}\"\n\n{SCORING_REQUEST}"
        answer = self.session.ask(picture, question, "")
        if answer.error:
            return None, answer.error
        found = parse_score(answer.text)
        return found, answer.text.strip().replace("\n", " ")[:160]

    def close(self) -> None:
        if self.session is not None:
            self.session.close()
            self.session = None
