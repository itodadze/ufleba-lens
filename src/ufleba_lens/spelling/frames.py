"""Case frames from grammatical class/screeve; no noun identities or positions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CaseFrame:
    series: str
    subject: str
    object: str
    indirect_object: bool = False


def class1_frame(screeve, *, indirect_object=False):
    if screeve in {"present", "future"}:
        return CaseFrame("present_future", "nominative", "dative", indirect_object)
    if screeve in {"aorist", "optative"}:
        return CaseFrame("aorist_optative", "ergative", "nominative", indirect_object)
    return None


def resolve_frame(readings, lexicon, *, require_valency=True, report=None):
    def reject(code, message):
        if report is not None:
            report(code, message)
        return None

    if not readings:
        return reject(
            "missing_verb_analysis", "No usable finite-verb analysis was available."
        )
    frames = set()
    for reading in readings:
        entry = lexicon.verb_frame(reading)
        if entry is None:
            return reject(
                "unclassified_verb",
                "Not every verb reading has an established class and lexical frame.",
            )
        if reading.features.inverted:
            return reject(
                "inverted_agreement",
                "Inverted agreement is outside these class-1 case checks.",
            )
        indirect = entry.indirect_object
        if reading.features.object_role == "indirect_object":
            indirect = True
        if require_valency and indirect is None:
            return reject(
                "uncertain_valency",
                "The lexical entry does not establish whether an indirect object is possible.",
            )
        frame = class1_frame(
            reading.features.screeve,
            indirect_object=indirect if require_valency else False,
        )
        if frame is None:
            return reject(
                "unsupported_screeve",
                "This screeve is outside the supported class-1 case frames.",
            )
        frames.add(frame)
    return (
        next(iter(frames))
        if len(frames) == 1
        else reject(
            "ambiguous_frame",
            "The verb readings license different case or valency frames.",
        )
    )
