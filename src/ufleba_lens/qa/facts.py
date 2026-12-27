"""Small reviewed extraction rules, not a general legal knowledge base.

Rules recognize propositions in quotations rather than passage IDs or questions.
Numbers are read from text. Scope is part of a relation: a marketing fee rule
does not become a rule about every consent or every shop fee. Passage context
and source locations accompany each fact; they are not mined for extra facts.
"""

import re
from dataclasses import asdict, dataclass

from ufleba_lens.retrieval.passages import Passage
from ufleba_lens.summarization.sentences import sentence_spans


@dataclass(frozen=True)
class Relation:
    label: str
    query: str
    pattern: str
    value: bool | str | None
    unit: str | None = None
    context_guard: str | None = None


RELATIONS = {
    "guarantee_replaces": Relation(
        "კომერციული გარანტია კანონისმიერს არ ანაცვლებს",
        "კომერციული გარანტია არ ანაცვლებს კანონისმიერ გარანტიას",
        r"კომერციული გარანტია არ ანაცვლებს კანონისმიერ გარანტიას",
        False,
    ),
    "guarantee_years": Relation(
        "კანონისმიერი გარანტიის ხანგრძლივობა",
        "კანონისმიერი გარანტია ხანგრძლივობა წელია",
        r"კანონისმიერ გარანტიას, რომლის ხანგრძლივობაც (?P<number>\d+) წელია",
        None,
        "years",
    ),
    "late_defect_burden": Relation(
        "მომხმარებელმა უნდა დაამტკიცოს, რომ 6 თვის შემდეგ აღმოჩენილი ნაკლი მიწოდებისას უკვე არსებობდა",
        "ნაკლის 6 თვის შემდეგ მომხმარებელს თავად მტკიცება",
        r"ნაკლის 6 თვის შემდეგ აღმოჩენის შემთხვევაში, მომხმარებელს თავად მოუწევს იმის მტკიცება",
        "consumer",
    ),
    "withdrawal_days": Relation(
        "დისტანციური შეძენიდან გასვლის ვადა",
        "დისტანციურად შეძენილი საქონელი დღის განმავლობაში დაბრუნება",
        r"(?P<number>\d+) დღის განმავლობაში დააბრუნოს დისტანციურად შეძენილი",
        None,
        "days",
    ),
    "withdrawal_start": Relation(
        "საქონლისთვის ვადა ჩაბარებიდან, მომსახურებისთვის კი ხელშეკრულების დადებიდან ითვლება",
        "დისტანციური ვადის ათვლა ნივთის ჩაბარებიდან მომსახურების ხელშეკრულების დადების",
        r"ვადის ათვლა დაიწყება ნივთის ჩაბარებიდან ან მომსახურების ხელშეკრულების დადების მომენტიდან",
        "handover_or_service_contract",
        context_guard="withdrawal",
    ),
    "refund_days": Relation(
        "დისტანციური შეძენის გაუქმებისას თანხის დაბრუნების ვადა",
        "დისტანციურად გადახდილი თანხა მიტანის ხარჯის ჩათვლით დღის განმავლობაში",
        r"დისტანციურად შეძენილი .*?დაუბრუნოს გადახდილი თანხა.*?(?P<number>\d+) დღის განმავლობაში",
        None,
        "days",
    ),
    "refund_start": Relation(
        "თანხის დაბრუნების ვადის ათვლის დასაწყისი",
        "თანხის დაბრუნების ვადა შეტყობინების მიღებიდან",
        r"(?!)",
        None,
    ),
    "delivery_days": Relation(
        "ხელშეკრულების დადებიდან მიწოდების მაქსიმალური ვადა, თუ ხელშეკრულებით სხვა რამ არ არის გათვალისწინებული",
        "საქონლის მიწოდება კალენდარული ხელშეკრულებით სხვა რამ",
        r"ხელშეკრულების დადებიდან არაუგვიანეს (?P<number>\d+) კალენდარული დღისა, თუ ხელშეკრულებით სხვა რამ არ არის გათვალისწინებული",
        None,
        "days",
    ),
    "order_confirmation": Relation(
        "ელექტრონული შეკვეთის მიღება დაუყოვნებლივ უნდა დადასტურდეს",
        "ელექტრონული შეკვეთის მიღება დაუყოვნებლივ დაადასტუროს",
        r"შეკვეთას ელექტრონული საშუალებებით განათავსებს, .*?დაუყოვნებლივ უნდა დაადასტუროს",
        "immediately",
    ),
    "order_correction": Relation(
        "შეცდომის გამოსწორების ტექნიკური საშუალებები შეკვეთის საბოლოო განთავსებამდე უნდა იყოს უზრუნველყოფილი",
        "შეკვეთის საბოლოოდ განთავსებამდე შეცდომის გამოსწორებისთვის ტექნიკური საშუალებებით",
        r"ვალდებულია შეკვეთის საბოლოოდ განთავსებამდე.*?შეცდომის იდენტიფიცირებისა და გამოსწორებისთვის აუცილებელი ტექნიკური საშუალებებით",
        True,
    ),
    "marketing_consent": Relation(
        "პირდაპირი მარკეტინგისთვის მონაცემთა სუბიექტის თანხმობა აუცილებელია",
        "პირდაპირი მარკეტინგის მონაცემთა დამუშავება მხოლოდ თანხმობით",
        r"პირდაპირი მარკეტინგის მიზნით მონაცემთა დამუშავება შეიძლება მხოლოდ მონაცემთა სუბიექტის თანხმობით",
        True,
    ),
    "marketing_fee": Relation(
        "პირდაპირი მარკეტინგის თანხმობის გამოხმობისთვის საფასურის დაწესება დაუშვებელია",
        "თანხმობის გამოხმობის უფლების საფასური დაუშვებელია",
        r"დაუშვებელია, .*?თანხმობის გამოხმობის უფლების განსახორციელებლად დაწესებულ იქნეს საფასური",
        False,
        context_guard="direct-marketing",
    ),
    "consent_anytime": Relation(
        "მონაცემთა სუბიექტს თანხმობის გამოხმობა ნებისმიერ დროს შეუძლია",
        "ნებისმიერ დროს გამოიხმოს გაცემული თანხმობა",
        r"უფლება აქვს, ნებისმიერ დროს, .*?გამოიხმოს მის მიერ გაცემული თანხმობა",
        True,
    ),
    "consent_same_form": Relation(
        "თანხმობის გამოხმობა იმავე ფორმით შეიძლება, რომლითაც იგი გაიცა",
        "თანხმობა გამოიხმოს იმავე ფორმით რომლითაც თანხმობა განაცხადა",
        r"უფლება აქვს, თანხმობა გამოიხმოს იმავე ფორმით, რომლითაც თანხმობა განაცხადა",
        True,
    ),
    "complaint_years": Relation(
        "სააგენტოსთვის მიმართვის ვადა დარღვევის ჩადენიდან",
        "სააგენტოსთვის მიმართვა დარღვევის ჩადენიდან წლის განმავლობაში",
        r"სააგენტოსთვის მიმართვა დარღვევის ჩადენიდან (?P<number>\d+) წლის განმავლობაში",
        None,
        "years",
    ),
    "minor_defect_cancellation": Relation(
        "ნაკლის გამო ხელშეკრულებაზე უარის თქმის უფლება არ წარმოიშობა, თუ ნაკლი უმნიშვნელოა",
        "ხელშეკრულებაზე უარი საქონლის ნაკლი უმნიშვნელოა",
        r"არ აქვს უფლება, უარი თქვას ხელშეკრულებაზე, თუ საქონლის ნაკლი უმნიშვნელოა",
        False,
    ),
}


@dataclass(frozen=True)
class Fact:
    relation: str
    value: bool | int | str
    unit: str | None
    passage: Passage
    start: int
    end: int
    scope_origin: str

    @property
    def quote(self):
        return self.passage.text[self.start : self.end]

    def to_dict(self):
        return {**asdict(self), "quote": self.quote}


def extract_facts(passages, relation):
    rule = RELATIONS[relation]
    facts = []
    for passage in passages:
        if rule.context_guard and rule.context_guard not in passage.context:
            continue
        for match in re.finditer(rule.pattern, passage.text):
            value = (
                int(match["number"]) if "number" in match.groupdict() else rule.value
            )
            spans = [
                s
                for s in sentence_spans(passage.text)
                if s.start < match.end() and s.end > match.start()
            ]
            prefix = passage.text[spans[0].start : match.start()]
            if re.search(
                r"არ არის მართალი|არასწორია|\b(?:თქვა|ამტკიცებს|ვარაუდობს|ალბათ|შესაძლოა)\b",
                prefix,
            ):
                continue
            facts.append(
                Fact(
                    relation,
                    value,
                    rule.unit,
                    passage,
                    spans[0].start,
                    spans[-1].end,
                    "quotation_and_reviewed_context"
                    if rule.context_guard
                    else "quotation",
                )
            )
    return tuple(facts)


def render_fact(fact):
    label = RELATIONS[fact.relation].label
    if fact.unit:
        unit = (
            "კალენდარული დღე"
            if fact.relation == "delivery_days"
            else "დღე"
            if fact.unit == "days"
            else "წელი"
        )
        return f"{label}: {fact.value} {unit}."
    return label + "."
