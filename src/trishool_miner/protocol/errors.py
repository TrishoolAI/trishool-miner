class ProtocolError(ValueError):
    """A frame we refuse. `code` is stable and safe to log or send back; the text never
    holds message contents."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
