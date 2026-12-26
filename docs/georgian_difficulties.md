# Georgian language difficulties

These Phase 1 prototypes demonstrate selected rules, not complete Georgian language understanding. They use explicitly supplied grammatical analyses and context where required. Sentence IDs refer to the [annotated corpus](../data/annotation_trial.json); reordered examples are controlled variations, not additional corpus records.

## 1. ზმნის პოლიპერსონალური უღლება და მწკრივები

- **Problem:** A verb encodes multiple participants; interpreting its markers depends on its conjugation pattern and screeve.
- **Example:** C03 and C12 both use **გამოგიგზავნით**, but the intended senders are **I** and **we**, respectively. C11's **გამოგიგზავნეთ** belongs to a different screeve.
- **Prototype:** [`analyze_verb()`](../src/ufleba_lens/prototypes/morphology.py) returns possible agreement/screeve readings for a small sending pattern and two lexical examples. Explicit agreement hints narrow alternatives.
- **Later:** Phase 2 replaces this limited recognizer with an FST and reusable conjugation rules; Phase 3 supplies sentence context for disambiguation.

## 2. მორფოლოგიური ომონიმია

- **Problem:** Identical surface forms can have different grammatical analyses.
- **Example:** **გასაყიდი ფასი** (L01): adjective nominative; **გასაყიდი ფასის** (L03): adjective genitive. **დამატებით** is an adjective in C33 and an adverb in C35.
- **Prototype:** [`disambiguate()`](../src/ufleba_lens/prototypes/disambiguation.py) filters supplied alternatives using a known modifier–head relationship and selected case/POS rules. Insufficient context preserves ambiguity.
- **Later:** Phase 2 generates alternatives from morphology; Phase 3 discovers modifier relationships automatically.

## 3. ერგატიული კონსტრუქცია

- **Problem:** A subject is not always nominative. Case patterns depend on verb class and screeve.
- **Example:** C06: **გამყიდველმა თეთრი დინამიკი გამომიგზავნა**. **გამყიდველმა** is the ergative subject; **დინამიკი** is the nominative direct object.
- **Prototype:** [`analyze_clause()`](../src/ufleba_lens/prototypes/syntax.py) assigns roles using declared class-1 transitive case frames: nominative/dative in present/future, ergative/nominative in aorist/optative. Competing phrases remain alternatives.
- **Later:** Phase 2 supplies verb analyses; Phase 3 extends role assignment to more constructions, coordination, and automatically detected phrases/clauses.

## 4. თავისუფალი სიტყვათწყობა

- **Problem:** Position alone cannot reliably identify grammatical roles. Reordering can preserve roles while changing emphasis.
- **Example:** C06-based variations: **გამყიდველმა თეთრი დინამიკი გამომიგზავნა** / **თეთრი დინამიკი გამყიდველმა გამომიგზავნა**.
- **Prototype:** [`analyze_ordered_clause()`](../src/ufleba_lens/prototypes/syntax.py) accepts intact noun phrases and a predicate in different positions. All six controlled subject/object/verb orders produce the same dependency links.
- **Later:** Phase 3 parses raw text and handles broader structures. Information structure and emphasis require additional analysis; arbitrary word shuffling is not assumed valid.

## 5. მიბმული თანდებულები და მეშველი ზმნის მოკლე ფორმები

- **Problem:** One written token may contain multiple grammatical components, but similar endings need not have the same function.
- **Example:** **კავშირშია → კავშირ + ში + ა** (S19); **მიმიღია** (C16) stays a whole finite verb. Genitive emphatic **ა** must not be mistaken for a copula.
- **Prototype:** [`segment_word()`](../src/ufleba_lens/prototypes/morphology.py) combines licensed nominal bases with selected bound endings. Known finite verbs stay intact; unsupported bases remain unknown.
- **Later:** Phase 2 expands the lexicon and models declensions, additional postpositions, clitics, and copula patterns through the FST.

## 6. უარყოფა და მოდალობა

- **Problem:** Negation, inability, necessity, and prohibition change how an event should be interpreted.
- **Example:** C25: **წაშლა არ მომითხოვია** denies a request. L06: **უნდა დაადასტუროს** expresses necessity, not a completed confirmation.
- **Prototype:** [`analyze_statement()`](../src/ufleba_lens/prototypes/semantics.py) recognizes local preverbal **არ / ვერ / ნუ / უნდა** within a supplied predicate scope. Combined cues preserve scope uncertainty; **უნდა** does not automatically mean legal obligation.
- **Later:** Phases 3–4 add clause-level scope and logical representations for conditions, negation, and modality. Absence of a recognized cue must not establish factuality.

## 7. გამოუთქმელი მონაწილეები

- **Problem:** Subjects or objects may be omitted as separate words while agreement still carries information about them.
- **Example:** C11: **დასტური უკვე გამოგიგზავნეთ** omits an explicit sender pronoun. The form alone permits multiple sender/recipient readings.
- **Prototype:** [`infer_omitted_participants()`](../src/ufleba_lens/prototypes/participants.py) recovers unexpressed subject/indirect-object person and number from existing verb analyses. Correlated alternatives stay together; identities are not invented.
- **Later:** Phase 2 broadens agreement coverage; Phase 3 connects omitted roles to syntax and discourse participants using contextual evidence.

## 8. ნაცვალსახელის მიმართება

- **Problem:** A pronoun must be connected to an earlier referent; grammatical compatibility alone may leave several candidates.
- **Example:** L19: **მომსახურების მიმღებს … მისთვის მიწოდებული ინფორმაციის**. **მისთვის** refers to the service recipient in the intended reading.
- **Prototype:** [`resolve_reference()`](../src/ufleba_lens/prototypes/coreference.py) filters an explicitly supplied eligible mention pool by person/number. It preserves ambiguous or unknown matches without choosing the nearest mention or guessing gender.
- **Later:** Phase 3 adds mention detection, discourse scope, binding constraints, and semantic compatibility. A unique match in a supplied pool is not independent proof of identity.

## 9. თავაზიანობის მრავლობითი

- **Problem:** Grammatical plural does not necessarily mean multiple real people.
- **Example:** C07's **გთხოვთ** has a second-person plural recipient, which can address one person politely or several people.
- **Prototype:** [`interpret_address()`](../src/ufleba_lens/prototypes/participants.py) separates grammatical agreement from possible addressee counts and honorific register. Politeness alone still allows one or multiple addressees.
- **Later:** Phase 3 combines grammatical analyses with explicit dialogue context. The system should retain uncertainty when headcount or register is not established.
