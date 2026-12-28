"""Shared, language-independent distinctions preserved by both grammars."""

from dataclasses import asdict, dataclass


class Unsupported(ValueError):
    """The whole input cannot be interpreted by one supported production."""


class Ambiguous(Unsupported):
    """A supported surface cue has unresolved scope or competing role readings."""


@dataclass(frozen=True)
class Nominal:
    concept: str
    modifiers: tuple[str, ...] = ()
    number: str = "singular"

    def __post_init__(self):
        if self.number not in {"singular", "plural"}:
            raise ValueError("Unsupported nominal number")
        object.__setattr__(self, "modifiers", tuple(sorted(set(self.modifiers))))


@dataclass(frozen=True)
class Property:
    concept: str
    negative: bool = False


@dataclass(frozen=True)
class Deadline:
    value: int
    unit: str = "day"
    anchor: str | None = None
    contract_condition: bool | None = None

    def __post_init__(self):
        if type(self.value) is not int or not 0 < self.value <= 10000:
            raise Unsupported("A deadline needs an integer from 1 to 10000")
        if self.unit not in {"day", "calendar_day", "month", "year"}:
            raise Unsupported("Unsupported deadline unit")
        if self.anchor not in {None, "contract_conclusion"}:
            raise Unsupported("Unsupported deadline starting point")
        if (
            self.contract_condition is not None
            and type(self.contract_condition) is not bool
        ):
            raise TypeError("Contract condition must have explicit polarity")
        if self.contract_condition is not None and self.anchor != "contract_conclusion":
            raise Unsupported(
                "The scoped contract exception needs its quoted starting point"
            )
        if self.contract_condition is not None and self.unit != "calendar_day":
            raise Unsupported(
                "The reviewed scoped contract deadline uses calendar days"
            )


@dataclass(frozen=True)
class Meaning:
    kind: str
    subject: Nominal | None = None
    property: Property | None = None
    quantifier: str = "bare"
    action: str | None = None
    patient: Nominal | None = None
    recipient: Nominal | None = None
    modality: str | None = None
    deadline: Deadline | None = None
    manner: str | None = None
    condition: "Meaning | None" = None
    consequent: "Meaning | None" = None

    def validate(self):
        if self.kind == "conditional":
            if (
                self.subject is not None
                or self.property is not None
                or self.action is not None
                or self.patient is not None
                or self.recipient is not None
                or self.modality is not None
                or self.deadline is not None
                or self.manner is not None
                or self.quantifier != "bare"
            ):
                raise ValueError(
                    "Conditional meaning takes two clauses, not flattened roles"
                )
            if (
                self.condition is None
                or self.consequent is None
                or self.condition.kind != "property"
                or self.condition.quantifier != "bare"
                or self.consequent.kind not in {"property", "modal"}
            ):
                raise Unsupported(
                    "Only a property condition and one property/modal consequence are supported"
                )
            self.condition.validate()
            self.consequent.validate()
            return self
        if (
            not isinstance(self.subject, Nominal)
            or self.condition is not None
            or self.consequent is not None
        ):
            raise ValueError("A clause needs a subject and no nested condition")
        if self.kind in {"property", "existence"}:
            if any(
                v is not None
                for v in (
                    self.action,
                    self.patient,
                    self.recipient,
                    self.modality,
                    self.deadline,
                    self.manner,
                )
            ):
                raise ValueError(
                    "Property/existence clauses cannot silently take action roles"
                )
            if self.kind == "property" and (
                not isinstance(self.property, Property)
                or self.quantifier not in {"bare", "all", "none"}
            ):
                raise ValueError(
                    "Property clauses need a property and supported quantifier"
                )
            if self.kind == "existence" and (
                self.property is not None
                or self.quantifier not in {"exists", "no_exists"}
            ):
                raise ValueError("Existence clauses need an existential quantifier")
            if self.quantifier == "none" and self.property.negative:
                raise Ambiguous("Negative universal concord is represented once")
        elif self.kind == "modal":
            if (
                self.property is not None
                or self.quantifier not in {"bare", "all"}
                or not self.action
                or not isinstance(self.patient, Nominal)
            ):
                raise ValueError("Modal clauses need an action and patient")
            if self.modality not in {
                "required",
                "not_required",
                "permitted",
                "not_permitted",
                "forbidden",
            }:
                raise Unsupported("Unsupported or ambiguous modality")
            if self.subject.number != "singular":
                raise Unsupported(
                    "Plural modal actors need additional Georgian agreement rules"
                )
            if self.manner not in {None, "without_delay"}:
                raise Unsupported("Unsupported action manner")
        else:
            raise ValueError("Unknown semantic construction")
        return self

    def to_dict(self):
        self.validate()
        return asdict(self)
