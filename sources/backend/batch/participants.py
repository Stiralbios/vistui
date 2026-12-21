"""Participant attribution shared by the batch chat prompts and decision states.

The chatgroup config carries the display names (and genders) of the conversation's two
participants. Chat prompts render a speaker label ("Aurélien (user)"); decision states
carry the name and role as separate fields.
"""

from backend.chatgroup.models import ChatGroupDO
from backend.message.constants import MessageRole
from backend.message.models import MessageDO


def participant_names(chatgroup: ChatGroupDO) -> tuple[str, str]:
    """Resolve the display names of the two participants from the chatgroup config;
    unset names fall back to the generic ones."""
    user_name = chatgroup.config.get("user_name") or "the user"
    assistant_name = chatgroup.config.get("assistant_name") or "the assistant"
    return user_name, assistant_name


def participant_genders(chatgroup: ChatGroupDO) -> tuple[str, str]:
    """Resolve the genders of the two participants from the chatgroup config; unset
    genders fall back to 'unspecified'."""
    user_gender = chatgroup.config.get("user_gender") or "unspecified"
    assistant_gender = chatgroup.config.get("assistant_gender") or "unspecified"
    return user_gender, assistant_gender


def speaker_name(message: MessageDO, user_name: str, assistant_name: str) -> str:
    """Display name of the participant who wrote the message. System messages belong
    to neither participant, so they are named by role."""
    if message.role == MessageRole.SYSTEM:
        return MessageRole.SYSTEM.value
    return assistant_name if message.role == MessageRole.ASSISTANT else user_name


def speaker_label(message: MessageDO, user_name: str, assistant_name: str) -> str:
    """Speaker name plus role for the textual chat prompts ("Aurélien (user)")."""
    if message.role == MessageRole.SYSTEM:
        return MessageRole.SYSTEM.value
    return f"{speaker_name(message, user_name, assistant_name)} ({message.role})"
