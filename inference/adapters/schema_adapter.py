from .base import Binary
from ..interfaces import Request, EncodedQuestion, ServerSpec


class Clef(Binary):
    true_index = 0

    def server_spec(self, info):
        return ServerSpec("inference.adapters.clef")

    def encode(self, item):
        from .clef.template import shared_state_and_fields, encode_state_fields

        state, fields = shared_state_and_fields(
            item.context, item.question, item.choices
        )
        groups = encode_state_fields(self.tok, state, fields)
        parts = [
            Request(
                g["input_ids"],
                tuple(i - 1 for i in g["candidate_indices"]),
                layout=g["layout"],
            )
            for g in groups
        ]
        return EncodedQuestion(parts, len(item.choices))
