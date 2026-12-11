"""One normaliser for pool, train and test text."""
import re
_MD_EMPH = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1|(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])")
_HEAD = re.compile(r"^\s{0,3}#{1,6}\s+", re.M)
_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+", re.M)
_WS = re.compile(r"\s+")


def normalize(t: str) -> str:
    t = "" if t is None else str(t)
    t = _MD_EMPH.sub(lambda m: m.group(2) or m.group(3) or "", t)
    t = _HEAD.sub("", t)
    t = _BULLET.sub("", t)
    t = _WS.sub(" ", t)          # collapses line breaks and runs of whitespace
    return t.strip()
