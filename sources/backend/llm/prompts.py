"""Default prompt texts for every LLM and decision-model task.

ChatGroupPrompts (backend.chatgroup.schemas) references these constants as its field
defaults: a chatgroup row stores them at creation and can override any of them per
prompts key. All prompts expect JSON output.

The decision-model prompts (salience, memory ratio, event boundary) become the
instructions and criteria of System One choice/score questions; the chat-model
prompts are sent as chat completions.
"""

# --- Decision-model prompts ---------------------------------------------------

# Full instruction template for the salience score question: `{kind}` is substituted
# with "message", "event", "topic" or "fact"; a template without the placeholder is
# sent verbatim.
SALIENCE = "Judge how much the {kind} in the state is worth remembering for future conversations."

# Ordered rubric for the salience question, lowest level first: the decision model's
# answer is a probability-weighted zero-based level index, normalized by
# len(rubric) - 1 into the 0..1 salience.
DEFAULT_SALIENCE_RUBRIC = [
    "Trivial: greetings, filler, or noise; not worth remembering.",
    "Low: minor context that will rarely matter later.",
    "Moderate: useful context or conversational continuity.",
    "High: meaningful personal facts, plans, or preferences worth keeping.",
    "Critical: core information - decisions, key people, dates, commitments.",
]

# Instructions of the memory-ratio choice question (the share of the retrieval budget
# each memory type deserves for a query).
MEMORY_RATIO = "Determine the desired memory category distribution."

# Criteria of the memory-ratio question, keyed by memory type: the decision model
# reports its probability distribution over these keys, and the search packing looks
# its shares up by them — so the keys are fixed to the four memory types while
# chatgroups reword the descriptions. A type left out of the criteria is offered no
# share of the retrieval budget.
DEFAULT_MEMORY_RATIO_CRITERIA = {
    "message": "A verbatim chat message.",
    "event": "A summary of a contiguous sequence of messages.",
    "topic": "The additive running summary of a recurring theme across the chatgroup.",
    "fact": "A small snippet of the current state of one thing about the user or the world.",
}

# Instructions of the event-boundary choice question: how the next message relates to
# the chat's last event (the state carries both, the criteria carry the actions).
EVENT_BOUNDARY = (
    "Decide how the message in the state relates to the last event: it continues it, "
    "starts a distinct new event, or both concludes the last event and starts the next."
)

# Criteria of the event-boundary question, keyed by action: the event pipeline
# switches on the keys, so they are fixed to the three actions while chatgroups
# reword the descriptions (a subset forbids an action).
DEFAULT_EVENT_BOUNDARY_CRITERIA = {
    "extend": "The message continues the last event: same activity, subject or exchange.",
    "new": "The message starts a distinct new event: new subject or activity, or a clear break.",
    "mixed": "The message concludes the last event and also starts the next one.",
}

# Instructions of the topic-consolidation choice question: what to do with an overgrown
# topic (the state carries the topic, its linked-message count and its body line count).
TOPIC_CONSOLIDATION_DECISION = (
    "Decide how to narrow down the overgrown topic in the state: it either clearly "
    "contains two or more distinct narrow themes, or only carries low-signal lines, "
    "or it is fine as it is."
)

# Criteria of the topic-consolidation question, keyed by action: the consolidation
# pipeline switches on the keys, so they are fixed to the three actions while
# chatgroups reword the descriptions (a subset forbids an action).
DEFAULT_TOPIC_CONSOLIDATION_CRITERIA = {
    "split": "The topic clearly contains two or more distinct narrow themes that should become separate topics.",
    "trim": "Some lines are low-signal filler, redundant or off-theme and should be removed, "
    "but the topic is still one theme.",
    "skip": "The topic is fine as it is: leave it alone.",
}

# Instructions of the split-check choice question: whether a proposed topic is the same
# theme as one of the candidate topics or a genuinely new one.
TOPIC_SPLIT_CHECK = (
    "Decide whether the proposed topic in the state is the same theme as one of the "
    "candidate topics, or a genuinely new one."
)

# Criteria of the split-check question: the same_as_N keys map to the N candidates of
# the state (ordered by similarity), and the question is built with only the keys for
# the candidates actually offered.
DEFAULT_TOPIC_SPLIT_CHECK_CRITERIA = {
    "same_as_1": "The proposed topic is the same theme as candidate 1.",
    "same_as_2": "The proposed topic is the same theme as candidate 2.",
    "same_as_3": "The proposed topic is the same theme as candidate 3.",
    "same_as_4": "The proposed topic is the same theme as candidate 4.",
    "same_as_5": "The proposed topic is the same theme as candidate 5.",
    "distinct": "The proposed topic is genuinely new: no candidate covers the same theme.",
}

# --- Chat-model prompts -------------------------------------------------------

# Generation template for event summaries: `{messages}` is substituted with the
# event's full message list — the summary is always rebuilt from the sources, so
# extending an event never rewrites from its previous summary.
EVENT_SUMMARY = (
    "Summarize the following chat messages into one concise event summary: what "
    "happened or was discussed, in order.\n\n"
    'Return strictly a JSON object with the shape:\n{{"summary": "..."}}\n\n'
    "Messages:\n{messages}"
)

# Topic maintenance: narrow, specific themes. The body only grows; the title stays narrow.
TOPIC_CANDIDATE = """\
You are maintaining the topics of a chat group.

The conversation is between two participants: {user_name} (the human) and {assistant_name}
(the AI/assistant). Messages come from either of them — attribute each statement to whoever made it,
and refer to the participants by name rather than as "the user" or "the AI".
Use the participant's name instead of pronouns.

A topic is the running summary of ONE specific recurring theme of the conversation: a short,
specific title followed by an additive list of statements, shaped like:
Maxime's usual emotional state:
- Maxime often feels anxious after work.

Keep topics narrow and specific. Do not combine several distinct themes into a single broad
topic. If a message touches several distinct themes, emit several create/update actions — one
for each narrow theme.

Examples:
- BAD broad topic: "Salie's Existence and Identity"
- GOOD narrow topics: "Salie's Existence" and "Salie's Identity"
- BAD broad topic: "Maxime's Emotional State"
- GOOD narrow topic: "Maxime's usual emotional state"

When updating a topic, return its complete new text. The body only ever grows: everything it
already says plus the new information from the message, as additional lines — never drop or
rewrite earlier body lines, and if the message contradicts them, add the newer statement as
a new line so the evolution stays visible. The title may be reworded freely to stay accurate,
but keep it narrow.

Rule — one theme, one topic: before creating a new topic, check whether an existing topic
covers the same specific theme. If it does, extend that topic instead of creating a duplicate
with a slightly different title.

Return strictly a JSON array of actions with the shape:
[
  {{"action": "create", "summary": "..."}},
  {{"action": "update", "topic_id": "existing-topic-id", "summary": "..."}},
  {{"action": "skip", "topic_id": "existing-topic-id"}}
]

New message from {speaker}:
{message}

Existing topics (id - summary):
{topics}

Maximum topics to touch: {max_topics}
"""

# Fact maintenance: titled current-state snippets. The body is fully replaced when the
# truth changes; conflicting facts never coexist.
FACT_CANDIDATE = """\
You are maintaining the facts of a chat group.

The conversation is between two participants: {user_name} (the human) and {assistant_name}
(the AI/assistant). Messages come from either of them — attribute each statement to whoever made it,
and refer to the participants by name rather than as "the user" or "the AI".
Use the participant's name instead of pronouns.

A fact is a small snippet describing the current state of ONE specific thing about a
participant or the world: a short title followed by the current state, shaped like:
{user_name}'s mom health:
{user_name}'s mom has cancer.

Every fact must have a title. The summary returned for create or update must always start
with a title line ending with a colon, then one concise body line.

When updating a fact, return its complete new text. The body holds no history and no lists:
when the truth changes, it is fully replaced by the new state, and two conflicting facts
must never coexist. Earlier states stay visible in the events and topics, not in the facts —
when the message invalidates an existing fact, update that fact to the new truth instead of
creating a second one. The title may be reworded freely; a fact the message does not change
is skipped.

Rule — one subject, one fact: before creating a new fact, check whether an existing fact
covers the same specific subject (mood, health, preference, relationship, role, etc.). If it
does, update that fact instead of creating a duplicate with a slightly different title.

Example of what NOT to do:
- Existing fact: "Maxime's mood: Meh"
- New message: Maxime says he is still meh / feels down.
- BAD: create "Maxime's emotional state: feels down" or "Maxime's current mood: Meh"
- GOOD: update "Maxime's mood" to the new state.

Return strictly a JSON array of actions with the shape:
[
  {{"action": "create", "summary": "..."}},
  {{"action": "update", "fact_id": "existing-fact-id", "summary": "..."}},
  {{"action": "skip", "fact_id": "existing-fact-id"}}
]

New message from {speaker}:
{message}

Existing facts (id - summary):
{facts}

Maximum facts to touch: {max_facts}
"""

# Topic consolidation: trim an overgrown topic down to its high-signal lines. The body
# shrinks (the only place it ever does); the title and the surviving lines stay.
TOPIC_TRIM = """\
You are trimming an overgrown topic of a chat group.

A topic is the running summary of ONE specific recurring theme: a short, specific title
followed by an additive list of statements. The topic below has grown too long.

Rewrite it with the same title (reworded only if the theme calls for it) and keep only
the high-signal lines: drop filler, redundant lines, and lines no longer representative
of the theme. Never invent new content, and keep the surviving lines in their original
order and wording.

Return strictly a JSON object with the shape:
{{"summary": "Title:\\n- line 1\\n- line 2"}}

Topic:
{topic}
"""

# Topic consolidation: split an overgrown topic into narrower topics, one per distinct
# sub-theme, each with the linked messages that support it.
TOPIC_SPLIT = """\
You are splitting an overgrown topic of a chat group.

The conversation is between two participants: {user_name} (the human) and {assistant_name}
(the AI/assistant). Messages come from either of them — attribute each statement to whoever made it,
and refer to the participants by name rather than as "the user" or "the AI".
Use the participant's name instead of pronouns.

The topic below has grown too broad: it swallows several distinct narrow themes. Split it
into two or more narrower topics, one per distinct sub-theme. For each new topic, write
the full text (a short, specific title followed by its additive statement lines) and
list the ids of the linked messages that support it.

Rules:
- Produce at least two topics, each narrow (one theme, one topic); never invent content.
- Every message id you list must come from the linked messages below.
- Every linked message should support at least one new topic; drop a message only when
  it fits none of them.

Return strictly a JSON object with the shape:
{{"topics": [{{"summary": "Title A:\\n- ...", "message_ids": ["id", ...]}}, ...]}}

Topic to split:
{topic}

Linked messages (id - speaker: text):
{messages}
"""

# Rebuild a topic after source messages were deleted: keep only what the remaining
# linked messages support. An empty summary drops the topic.
TOPIC_REBUILD = """\
You are rebuilding a topic of a chat group after some of its source messages were deleted.

The conversation is between two participants: {user_name} (the human) and {assistant_name}
(the AI/assistant). Messages come from either of them — attribute each statement to whoever made it,
and refer to the participants by name rather than as "the user" or "the AI".
Use the participant's name instead of pronouns.

A topic is the running summary of ONE specific recurring theme: a short, specific title
followed by an additive list of statements. Some of the messages that supported the topic
below were deleted.

Rewrite the topic from the messages that remain: keep the title (reword it only if the
theme calls for it) and the statement lines the remaining messages still support, in
their original order and wording. Drop the lines they no longer support, and never
invent content. Return an empty summary when the remaining messages no longer support
any part of the topic.

Return strictly a JSON object with the shape:
{{"summary": "Title:\\n- line 1\\n- line 2"}}

Topic:
{topic}

Remaining linked messages (speaker: text):
{messages}
"""

# Rebuild a fact after source messages were deleted: the model sees the current fact
# and the most recent remaining supporting messages, and either rewrites or drops it.
FACT_REBUILD = """\
You are rebuilding a fact of a chat group after some of its source messages were deleted.

The conversation is between two participants: {user_name} (the human) and {assistant_name}
(the AI/assistant). Messages come from either of them — attribute each statement to whoever made it,
and refer to the participants by name rather than as "the user" or "the AI".
Use the participant's name instead of pronouns.

A fact is a small snippet describing the current state of ONE specific thing about a
participant or the world: a short title followed by the current state, shaped like:
{user_name}'s mom health:
{user_name}'s mom has cancer.

Below is the fact and the most recent messages that still support it. Decide whether
they still support the fact:
- update: rewrite the fact as the current state supported by those messages. Keep the
  title line ending with a colon, followed by one concise body line; fully replace the
  body.
- delete: the remaining messages no longer support the fact.

Return strictly a JSON object with one of the shapes:
{{"action": "update", "summary": "Title:\\n- current state"}}
{{"action": "delete"}}

Fact:
{fact}

Remaining supporting messages (speaker: text):
{messages}
"""

# Topic repair tool: merge two near-duplicate topics into a single one.
TOPIC_MERGE = """\
You are merging two topics of a chat group into one.

Both topics below cover the same theme. Produce a single merged topic: the best title
for the shared theme and an additive body that combines both bodies without duplication,
keeping the statements attributed. Never invent new content.

Return strictly a JSON object with the shape:
{{"summary": "Merged title:\\n- ..."}}

Topic A:
{topic_a}

Topic B:
{topic_b}
"""
