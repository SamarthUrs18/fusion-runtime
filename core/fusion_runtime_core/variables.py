"""Words that change from call to call: `{{name}}` in a greeting or a prompt.

    greeting="Hi {{name}}, you asked us about {{product}}."
    variables={"name": "there", "product": "our furniture"}     # said when a call has none of its own

A call's own values come from `Call.info`. `{{date}}` and `{{time}}` are always there: the moment the
call started, in `timezone`.

A variable nobody gave a default is an error when the agent is made, not something a caller hears.
"""
import re
from datetime import datetime
from typing import Any, Dict, Iterable, List, Mapping, Optional
from zoneinfo import ZoneInfo

CLOCK = ("date", "time")  # filled in by fusion; a variable can't take these names
# Words between double braces. Anything with quotes or colons in it (JSON in a prompt) isn't a variable.
_PLACEHOLDER = re.compile(r"\{\{\s*(\w[\w .\-]*?)\s*\}\}")


class VariableError(ValueError):
    """A variable that can't be filled in, or a name that can't be used."""


def check_names(names: Iterable[Any]) -> None:
    for name in names:
        if not isinstance(name, str) or not name.isidentifier():
            raise VariableError(f"{name!r} can't be a variable: use letters, digits and _, starting with a letter")
        if name in CLOCK:
            raise VariableError(f"{name!r} can't be a variable of yours: {{{{{name}}}}} is when the call started")


class Variables:
    """The defaults for a set of texts, and the clock they're filled in with."""

    def __init__(self, defaults: Optional[Mapping[str, Any]] = None, timezone: Optional[str] = None) -> None:
        if defaults is not None and not isinstance(defaults, Mapping):
            raise VariableError(f"variables= is a dict such as {{'name': 'there'}}, not {type(defaults).__name__}")
        self.defaults: Dict[str, str] = {}
        check_names(defaults or {})
        for name, value in (defaults or {}).items():
            self.defaults[name] = _words(value)
            if not self.defaults[name]:
                raise VariableError(f"variables={{{name!r}: ...}} needs words to say when a call has no {name}")
        self.timezone = timezone
        self._zone = _zone(timezone)

    @staticmethod
    def used_in(text: str) -> List[str]:
        return list(dict.fromkeys(_PLACEHOLDER.findall(text)))

    def check(self, text: str, where: str) -> None:
        """Raise VariableError for a variable that some call would leave unfilled."""
        for name in self.used_in(text):
            if name in CLOCK or name in self.defaults:
                continue
            check_names([name])
            raise VariableError(f"the {where} uses {{{{{name}}}}}, but there are no words for a call that comes "
                                f"without one: add variables={{{name!r}: \"...\"}}")

    def fill(self, text: str, values: Optional[Mapping[str, Any]] = None, now: Optional[datetime] = None) -> str:
        """The text for one call. `values` are the call's own; an empty one counts as missing.

        One pass: a value that itself contains {{...}} is said as it is.
        """
        if "{{" not in text:
            return text
        moment = now if now is not None else datetime.now(self._zone)

        def value(match: "re.Match[str]") -> str:
            name = match.group(1)
            if name == "date":
                return f"{moment:%A}, {moment.day} {moment:%B %Y}"
            if name == "time":
                return f"{moment.hour % 12 or 12}:{moment:%M %p}"
            return _words((values or {}).get(name)) or self.defaults.get(name) or match.group(0)

        return _PLACEHOLDER.sub(value, text)


def _words(value: Any) -> str:
    """A value as it's said: one line, so a stray line break in someone's data doesn't become a
    paragraph of its own in the prompt."""
    return " ".join(str(value).split()) if value is not None else ""


def _zone(name: Optional[str]) -> Optional[ZoneInfo]:
    if name is None:
        return None
    try:
        return ZoneInfo(name)
    except Exception:  # not found, or not a name at all
        raise VariableError(f"no time zone {name!r}: use a name such as 'Asia/Kolkata' or 'America/New_York' (if that's "
                            "what you did, this machine has no time zone data: pip install tzdata)") from None
