"""Question word families and scope cues; no answers or example lookups."""

import re

from ufleba_lens.summarization.sentences import sentence_spans
from ufleba_lens.text import normalize, tokenize


def begins(forms, *stems):
    return any(word.startswith(stem) for word in forms for stem in stems)


def root_in(forms, root):
    """A reviewed lexical root family, used only inside a domain construction."""
    return any(root in word for word in forms)


def distance_purchase(forms):
    medium = begins(forms, "ინტერნეტ", "ვებსაიტ", "ვებგვერდ")
    purchase = begins(forms, "შეძენ", "ნაყიდ", "შევიძინ", "ვიყიდ", "ნივთ", "საქონ")
    return medium and purchase


def period_start(local, whole):
    clock = begins(whole, "ვად", "პერიოდ", "დრო", "დღ")
    return clock and (
        root_in(local, "თვლ")
        or begins(local, "დროიდან", "საიდან", "მომენტიდან", "საწყის", "დაიწყ")
    )


def cost_question(forms):
    return begins(forms, "ღირს", "ღირებულ", "გადასახდელ")


def replacement(forms, lexical=None):
    def fallback(values):
        return root_in(values, "ცვლ") or begins(values, "ნაცვლად")

    return lexical.matches(forms, "replace", fallback) if lexical else fallback(forms)


def confirmation(forms):
    return root_in(forms, "დასტურ")


def return_action(forms, lexical=None):
    def fallback(values):
        return root_in(values, "ბრუნ")

    return lexical.matches(forms, "return", fallback) if lexical else fallback(forms)


def request_body(text):
    """Topic/object cues come from the active request; qualifiers remain elsewhere."""
    segment = text.rsplit(";", 1)[-1].strip()
    spans = sentence_spans(segment)
    return spans[-1].text if spans else text


def context_statement(clause, *, has_question):
    """Identify a past purchase statement to attach to the next request."""
    if not has_question or "?" in clause:
        return False
    forms = tuple(normalize(t.form) for t in tokenize(clause))
    request = begins(
        forms,
        "რამდენ",
        "როდის",
        "როდიდან",
        "საიდან",
        "რომელ",
        "რა",
        "შეიძლებ",
        "შემიძლია",
        "უნდა",
        "მაინტერეს",
        "მითხარ",
        "საჭირო",
        "მჭირდება",
    )
    past_purchase = begins(forms, "შევიძინ", "ვიყიდ", "დავაბრუნ", "განვათავს")
    return past_purchase and not request


def clauses(text):
    """Split coordinated requests; keep preceding sentence qualifiers attached."""
    pieces = re.split(r"(\s+(?:და|ასევე|ხოლო)\s+|;)", text)
    parts = [pieces[0].strip()] if pieces[0].strip() else []
    for separator, piece in zip(pieces[1::2], pieces[2::2], strict=True):
        piece = piece.strip()
        if not piece:
            continue
        # A noun list or a coordinated condition stays in the same request.
        # A second explicit request is preserved even when it is unsupported.
        new_request = re.search(
            r"რამდენ|როდის|როდიდან|საიდან|რომელ|რა |ვინ|ვის |შემიძლია|შეიძლება|აუცილებ|საჭირო|ბათილ|ანაცვლ|ხანგრძლივ|დასტურ|დადასტურ|უფასო|ფასიან|გამოხმ",
            piece,
        )
        if parts and separator != ";" and not new_request:
            parts[-1] += separator + piece
        else:
            parts.append(piece)
    result, context = [], []
    for part in parts:
        if context_statement(part, has_question="?" in text):
            context.append(part)
        else:
            result.append("; ".join((*context, part)))
            context.clear()
    return tuple((*result, *context))
