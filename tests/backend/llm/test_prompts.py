"""Tests for the default prompt texts in llm/prompts.py."""

import pytest
from backend.chatgroup.schemas import ChatGroupPrompts
from backend.llm import prompts
from pydantic import ValidationError


def test_chatgroup_prompts_defaults_are_the_prompt_constants():
    """ChatGroupPrompts uses the llm/prompts.py constants as its field defaults —
    one source of truth per prompt text, shared with the pipelines."""
    defaults = ChatGroupPrompts()
    assert defaults.salience == prompts.SALIENCE
    assert defaults.salience_rubric == prompts.DEFAULT_SALIENCE_RUBRIC
    assert defaults.memory_ratio == prompts.MEMORY_RATIO
    assert defaults.memory_ratio_criteria == prompts.DEFAULT_MEMORY_RATIO_CRITERIA
    assert defaults.event_boundary == prompts.EVENT_BOUNDARY
    assert defaults.event_boundary_criteria == prompts.DEFAULT_EVENT_BOUNDARY_CRITERIA
    assert defaults.event_summary == prompts.EVENT_SUMMARY
    assert defaults.topic_candidate == prompts.TOPIC_CANDIDATE
    assert defaults.fact_candidate == prompts.FACT_CANDIDATE


def test_decision_prompts_are_usable_question_material():
    """The decision-model constants are the material of System One questions: full
    instruction templates plus keyed criteria, and the salience template carries the
    {kind} placeholder the batch stages substitute."""
    assert prompts.SALIENCE.format(kind="message")
    assert set(prompts.DEFAULT_EVENT_BOUNDARY_CRITERIA) == {"extend", "new", "mixed"}
    assert set(prompts.DEFAULT_MEMORY_RATIO_CRITERIA) == {"message", "event", "topic", "fact"}
    assert len(prompts.DEFAULT_SALIENCE_RUBRIC) >= 2
    assert "{messages}" in prompts.EVENT_SUMMARY
    prompts.EVENT_SUMMARY.format(messages="sample")  # the template must survive formatting


def test_candidate_prompts_are_format_safe():
    """The candidate templates are formatted with the pipelines' fixed kwargs
    (speaker + participant names + the message and candidate list)."""
    prompts.TOPIC_CANDIDATE.format(
        message="m",
        speaker="s",
        topics="t",
        max_topics=1,
        user_name="u",
        assistant_name="a",
        user_gender="g",
        assistant_gender="g",
    )
    prompts.FACT_CANDIDATE.format(
        message="m",
        speaker="s",
        facts="f",
        max_facts=1,
        user_name="u",
        assistant_name="a",
        user_gender="g",
        assistant_gender="g",
    )
    assert "New message from {speaker}" in prompts.TOPIC_CANDIDATE
    assert "New message from {speaker}" in prompts.FACT_CANDIDATE


def test_topic_consolidation_prompts_are_wired_to_chatgroup_defaults():
    """The consolidation prompts exist as ChatGroupPrompts keys with the fixed action
    criteria keys the pipeline resolves and the split check's dynamic candidate keys."""
    defaults = ChatGroupPrompts()
    assert defaults.topic_consolidation_decision == prompts.TOPIC_CONSOLIDATION_DECISION
    assert defaults.topic_consolidation_decision_criteria == prompts.DEFAULT_TOPIC_CONSOLIDATION_CRITERIA
    assert set(prompts.DEFAULT_TOPIC_CONSOLIDATION_CRITERIA) == {"split", "trim", "skip"}
    assert defaults.topic_trim == prompts.TOPIC_TRIM
    assert defaults.topic_split == prompts.TOPIC_SPLIT
    assert defaults.topic_split_check == prompts.TOPIC_SPLIT_CHECK
    assert defaults.topic_split_check_criteria == prompts.DEFAULT_TOPIC_SPLIT_CHECK_CRITERIA
    assert set(prompts.DEFAULT_TOPIC_SPLIT_CHECK_CRITERIA) == {
        "same_as_1",
        "same_as_2",
        "same_as_3",
        "same_as_4",
        "same_as_5",
        "distinct",
    }
    assert defaults.topic_merge == prompts.TOPIC_MERGE


def test_topic_consolidation_templates_are_format_safe():
    """The consolidation templates are formatted with the pipeline's fixed kwargs."""
    prompts.TOPIC_TRIM.format(topic="t")
    prompts.TOPIC_SPLIT.format(
        topic="t", messages="m", user_name="u", assistant_name="a", user_gender="g", assistant_gender="g"
    )
    prompts.TOPIC_MERGE.format(topic_a="a", topic_b="b")
    assert "{topic}" in prompts.TOPIC_TRIM
    assert "{messages}" in prompts.TOPIC_SPLIT


def test_topic_consolidation_criteria_validation():
    """Chatgroups may reword the criteria and forbid actions by dropping keys, but
    cannot introduce keys the pipelines do not resolve."""
    with pytest.raises(ValidationError):
        ChatGroupPrompts(topic_consolidation_decision_criteria={"split": "s", "bogus": "b"})
    ChatGroupPrompts(topic_consolidation_decision_criteria={"split": "s", "skip": "k"})  # subsets allowed
    with pytest.raises(ValidationError):
        ChatGroupPrompts(topic_split_check_criteria={"same_as_1": "s"})  # too few options
    with pytest.raises(ValidationError):
        ChatGroupPrompts(topic_split_check_criteria={"same_as_1": "s", "same_as_9": "n", "distinct": "d"})
    ChatGroupPrompts(topic_split_check_criteria={"same_as_1": "s", "distinct": "d"})


def test_topic_consolidation_template_placeholders_validated():
    """The generation templates must keep their placeholders: without them the prompt
    would be built from nothing."""
    with pytest.raises(ValidationError):
        ChatGroupPrompts(topic_trim="no placeholder")
    with pytest.raises(ValidationError):
        ChatGroupPrompts(topic_split="topic only {topic}")
    with pytest.raises(ValidationError):
        ChatGroupPrompts(topic_merge="one side {topic_a}")


def test_prose_templates_ask_for_participant_names():
    """The templates that write attributed prose ask for participant names instead of
    pronouns, and still format with the fixed gender kwargs (kept for custom templates)."""
    for template in (prompts.TOPIC_CANDIDATE, prompts.FACT_CANDIDATE, prompts.TOPIC_SPLIT):
        assert "Use the participant's name instead of pronouns." in template
        assert "{user_gender}" not in template
        assert "{assistant_gender}" not in template
    prompts.TOPIC_CANDIDATE.format(
        message="m",
        speaker="s",
        topics="t",
        max_topics=1,
        user_name="u",
        assistant_name="a",
        user_gender="g",
        assistant_gender="g",
    )
    prompts.FACT_CANDIDATE.format(
        message="m",
        speaker="s",
        facts="f",
        max_facts=1,
        user_name="u",
        assistant_name="a",
        user_gender="g",
        assistant_gender="g",
    )
    prompts.TOPIC_SPLIT.format(
        topic="t", messages="m", user_name="u", assistant_name="a", user_gender="g", assistant_gender="g"
    )
    # The gender-free templates stay untouched.
    assert "user_gender" not in prompts.TOPIC_TRIM
    assert "user_gender" not in prompts.TOPIC_MERGE
    assert "user_gender" not in prompts.EVENT_SUMMARY
