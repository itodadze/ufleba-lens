# Georgian language difficulties

The original Phase 1 prototypes are retained as small teaching examples. The implemented paths below are used by the application; they do not imply complete Georgian understanding. Sentence IDs refer to the [annotated corpus](../data/corpus/annotated.json). Reordered examples preserve intact phrases and are not extra corpus records.

## 1. ზმნის პოლიპერსონალური უღლება და მწკრივები

- **Problem:** A verb encodes multiple participants; interpreting its markers depends on its conjugation pattern and screeve.
- **Example:** C03 and C12 both use **გამოგიგზავნით**, but the intended senders are **I** and **we**, respectively. C11's **გამოგიგზავნეთ** belongs to a different screeve.
- **Prototype:** [`analyze_verb()`](../src/ufleba_lens/prototypes/morphology.py) returns possible agreement/screeve readings for a small sending pattern and two lexical examples. Explicit agreement hints narrow alternatives.
- **Implemented:** [Verb FSTs](../src/ufleba_lens/morphology/verbs/fst.py) generate/analyze supported screeves and separate subject/object agreement. [Context diagnostics](../src/ufleba_lens/semantics/context.py), visible in Analyze text and Sentence meaning, retain paired participant alternatives and use compatible explicit pronouns.
- **Still limited / expansion:** Coverage follows lexical evidence and supported conjugation patterns. Agreement is not participant identity; broader contextual selection needs more clause/discourse analysis.

## 2. მორფოლოგიური ომონიმია

- **Problem:** Identical surface forms can have different grammatical analyses.
- **Example:** **გასაყიდი ფასი** (L01): adjective nominative; **გასაყიდი ფასის** (L03): adjective genitive. **დამატებით** is an adjective in C33 and an adverb in C35.
- **Prototype:** [`disambiguate()`](../src/ufleba_lens/prototypes/disambiguation.py) filters supplied alternatives using a known modifier–head relationship and selected case/POS rules. Insufficient context preserves ambiguity.
- **Implemented:** [Automatic sentence analysis](../src/ufleba_lens/semantics/raw.py) searches actual FST alternatives and accepts only a unique complete construction graph. Local adjective links enable [grammar checks](../src/ufleba_lens/spelling/syntax_links.py) without supplied links where safe.
- **Still limited / expansion:** Unknown or competing constructions abstain; unused features remain alternatives. General POS/lemma disambiguation is not implemented.

## 3. ერგატიული კონსტრუქცია

- **Problem:** A subject is not always nominative. Case patterns depend on verb class and screeve.
- **Example:** C06: **გამყიდველმა თეთრი დინამიკი გამომიგზავნა**. **გამყიდველმა** is the ergative subject; **დინამიკი** is the nominative direct object.
- **Prototype:** [`analyze_clause()`](../src/ufleba_lens/prototypes/syntax.py) assigns roles using declared class-1 transitive case frames: nominative/dative in present/future, ergative/nominative in aorist/optative. Competing phrases remain alternatives.
- **Implemented:** [Case-frame checks](../src/ufleba_lens/spelling/grammar_rules/clause_cases.py) now accept automatically detected reviewed animate-actor/domain-object clauses as well as supplied links. Selected semantic constructions also use ergative roles.
- **Still limited / expansion:** Automatic frames require reviewed verb senses and unambiguous domain participants. Inverted verbs, coordination and additional heads are excluded; more classes require reviewed frames.

## 4. თავისუფალი სიტყვათწყობა

- **Problem:** Position alone cannot reliably identify grammatical roles. Reordering can preserve roles while changing emphasis.
- **Example:** C06-based variations: **გამყიდველმა თეთრი დინამიკი გამომიგზავნა** / **თეთრი დინამიკი გამყიდველმა გამომიგზავნა**.
- **Prototype:** [`analyze_ordered_clause()`](../src/ufleba_lens/prototypes/syntax.py) accepts intact noun phrases and a predicate in different positions. All six controlled subject/object/verb orders produce the same dependency links.
- **Implemented:** [Automatic grammar links](../src/ufleba_lens/spelling/syntax_links.py) identify domain roles independently of noun position. [Simple obligations](../src/ufleba_lens/semantics/modal.py) preserve roles across intact participant-phrase reorderings. Both paths have reordering tests.
- **Still limited / expansion:** Complex construction rules retain ordering constraints. This does not cover arbitrary word shuffling, discontinuous phrases or information structure.

## 5. მიბმული თანდებულები და მეშველი ზმნის მოკლე ფორმები

- **Problem:** One written token may contain multiple grammatical components, but similar endings need not have the same function.
- **Example:** **კავშირშია → კავშირ + ში + ა** (S19); **მიმიღია** (C16) stays a whole finite verb. Genitive emphatic **ა** must not be mistaken for a copula.
- **Prototype:** [`segment_word()`](../src/ufleba_lens/prototypes/morphology.py) combines licensed nominal bases with selected bound endings. Known finite verbs stay intact; unsupported bases remain unknown.
- **Implemented:** The [morphology analyzer](../src/ufleba_lens/morphology/analyzer.py) handles licensed bound postpositions, copulas and additive clitics, with decompositions and underlying forms. Semantic rules consume those analyses.
- **Still limited / expansion:** Unknown hosts and unsupported attachments remain unresolved; finite verbs and look-alike endings must not be split by suffix alone.

## 6. უარყოფა და მოდალობა

- **Problem:** Negation, inability, necessity, and prohibition change how an event should be interpreted.
- **Example:** C25: **წაშლა არ მომითხოვია** denies a request. L06: **უნდა დაადასტუროს** expresses necessity, not a completed confirmation.
- **Prototype:** [`analyze_statement()`](../src/ufleba_lens/prototypes/semantics.py) recognizes local preverbal **არ / ვერ / ნუ / უნდა** within a supplied predicate scope. Combined cues preserve scope uncertainty; **უნდა** does not automatically mean legal obligation.
- **Implemented:** [Semantic scope rules](../src/ufleba_lens/semantics/builder.py), [logic translation](../src/ufleba_lens/fol) and [QA verification](../src/ufleba_lens/qa/logic.py) preserve their supported negation, permission, obligation and conditional structures. Generated explanations label negation.
- **Still limited / expansion:** Different modules support different constructions. Complex or ambiguous negation/modal scope abstains; absence of a cue never proves that an event happened.

## 7. გამოუთქმელი მონაწილეები

- **Problem:** Subjects or objects may be omitted as separate words while agreement still carries information about them.
- **Example:** C11: **დასტური უკვე გამოგიგზავნეთ** omits an explicit sender pronoun. The form alone permits multiple sender/recipient readings.
- **Prototype:** [`infer_omitted_participants()`](../src/ufleba_lens/prototypes/participants.py) recovers unexpressed subject/indirect-object person and number from existing verb analyses. Correlated alternatives stay together; identities are not invented.
- **Implemented:** [Context diagnostics](../src/ufleba_lens/semantics/context.py) expose subject/object agreement possibilities even without a full graph. [Permission constructions](../src/ufleba_lens/semantics/permission.py) recover a controlled omitted actor from the permission holder.
- **Still limited / expansion:** General omitted-role detection and discourse identity remain unresolved. Diagnostics describe possible unexpressed participants; they do not invent names or decide that every role lacks an explicit phrase.

## 8. ნაცვალსახელის მიმართება

- **Problem:** A pronoun must be connected to an earlier referent; grammatical compatibility alone may leave several candidates.
- **Example:** L19: **მომსახურების მიმღებს … მისთვის მიწოდებული ინფორმაციის**. **მისთვის** refers to the service recipient in the intended reading.
- **Prototype:** [`resolve_reference()`](../src/ufleba_lens/prototypes/coreference.py) filters an explicitly supplied eligible mention pool by person/number. It preserves ambiguous or unknown matches without choosing the nearest mention or guessing gender.
- **Implemented:** [Context diagnostics](../src/ufleba_lens/semantics/context.py) detect preceding nominal mentions and filter selected pronouns by number, excluding quoted mentions. Supported construction graphs separately resolve licensed relative/shared references.
- **Still limited / expansion:** Automatically collected mentions are only candidates, even when one remains. General binding, discourse eligibility, reflexives and cross-sentence identity resolution are not implemented.

## 9. თავაზიანობის მრავლობითი

- **Problem:** Grammatical plural does not necessarily mean multiple real people.
- **Example:** C07's **გთხოვთ** has a second-person plural recipient, which can address one person politely or several people.
- **Prototype:** [`interpret_address()`](../src/ufleba_lens/prototypes/participants.py) separates grammatical agreement from possible addressee counts and honorific register. Politeness alone still allows one or multiple addressees.
- **Implemented:** [Agreement checks](../src/ufleba_lens/spelling/grammar_rules/subject_agreement.py) keep grammatical plural. [Context diagnostics](../src/ufleba_lens/semantics/context.py) display one-person-polite and multiple-person possibilities for supported second-person plural roles.
- **Still limited / expansion:** Neither a plural marker nor agreement alone fixes headcount or register. Dialogue context would be needed to select a pragmatic interpretation.
