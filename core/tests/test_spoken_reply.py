"""What of a reply the user heard, so a cut-off reply is recorded as heard and not as written.

Found 7 Dec 2026: the caller cut in after about 1.6 s ("Our return policy is simple."), and the
history told the model it had also explained the thirty days, the refund time and "Shipping".
"""
import time

from fusion_runtime_core.contract import Message
from fusion_runtime_core.engine.barge_in import BargeInState, SpokenReply
from fusion_runtime_core.engine.conversation import Conversation


def _reply(*sentences, start=1000.0):
    """Sentences of (text, seconds of audio), all sent, the first at `start`."""
    reply = SpokenReply()
    for text, seconds in sentences:
        index = reply.start_sentence(text)
        reply.add_audio(index, seconds)
        reply.finish_sentence(index)
    reply.first_audio_at = start
    return reply


def test_whole_sentences_heard_and_a_share_of_the_one_cut_into():
    reply = _reply(("Our return policy is simple.", 1.5), ("You can return most items within thirty days.", 2.5))
    assert reply.heard(1000.0 + 1.5 + 1.25) == "Our return policy is simple. You can return most"


def test_all_of_it_when_it_finished_playing_and_none_before_it_started():
    reply = _reply(("One.", 1.0), ("Two.", 1.0))
    assert reply.heard(1010.0) == "One. Two."
    assert reply.heard(999.0) == ""
    assert reply.heard(None) == ""


def test_playback_counts_from_when_the_client_said_it_started():
    reply = _reply(("First sentence here.", 1.0), ("Second sentence here.", 1.0))
    reply.playback_started_at = 1000.8  # the speaker started late
    assert reply.heard(1001.5) == "First sentence"  # 0.7 s in, not 1.5 s


def test_a_sentence_still_being_made_is_measured_by_its_length():
    reply = SpokenReply()
    index = reply.start_sentence("This sentence has eight words in it, really.")
    reply.add_audio(index, 0.5)  # only half a second of it had been made
    reply.first_audio_at = 1000.0
    heard = reply.heard(1000.4)
    assert heard and "—" not in heard and len(heard.split()) < 4


def test_after_a_tool_call_only_the_answer_round_is_asked_for():
    reply = SpokenReply()
    for text in ("Let me check.", "It ships tomorrow."):
        index = reply.start_sentence(text)
        reply.add_audio(index, 1.0)
        reply.finish_sentence(index)
        reply.next_round()
    reply.first_audio_at = 1000.0
    assert reply.heard(1003.0, round=1) == "It ships tomorrow."
    assert reply.heard(1003.0) == "Let me check. It ships tomorrow."


def test_a_new_reply_starts_a_new_record_and_playback_is_noted():
    state = BargeInState()
    state.mark_speaking()
    first = state.reply
    state.set_playing(True)
    assert first.playback_started_at is None  # nothing sent yet, so not this reply's playback
    first.add_audio(first.start_sentence("Hi."), 0.5)
    state.set_playing(False)
    state.set_playing(True)
    assert first.playback_started_at is not None and first.playback_started_at <= time.monotonic()
    state.mark_speaking()
    assert state.reply is not first


def test_the_history_keeps_what_was_heard_of_a_recorded_reply():
    conversation = Conversation("s")
    stored = conversation.add_turn("What's your return policy?", "Our return policy is simple. Thirty days.")
    conversation.revise_reply(stored, "Our return policy is simple.")
    assert [(m.role, m.content) for m in conversation.messages_for("Next")][1:] == [
        ("user", "What's your return policy?"), ("assistant", "Our return policy is simple."), ("user", "Next")]


def test_a_reply_heard_not_at_all_leaves_and_the_question_joins_the_next():
    conversation = Conversation("s")
    stored = conversation.add_turn("Hello.", "Hi! How can I help?")
    conversation.revise_reply(stored, "")
    assert [(m.role, m.content) for m in conversation.messages_for("Are you open?")][1:] == [
        ("user", "Hello. Are you open?")]


def test_tool_calls_stay_when_the_answer_after_them_was_not_heard():
    conversation = Conversation("s")
    asked = Message(role="assistant", content="Let me check.")
    result = Message(role="tool", content="ships tomorrow", tool_call_id="c1")
    stored = conversation.add_turn("Where's my order?", "It ships tomorrow.", steps=[asked, result])
    conversation.revise_reply(stored, "")
    assert [m.role for m in conversation.messages_for("Thanks")][1:] == ["user", "assistant", "tool", "user"]


def test_a_turn_that_left_the_history_is_not_revised():
    conversation = Conversation("s")
    stored = conversation.add_turn("Hello.", "Hi!")
    conversation.retract_last_turn()
    conversation.revise_reply(stored, "")  # nothing to do, and no error
    assert conversation.messages_for("x")[1].content == "Hello. x"


def test_taking_back_a_turn_takes_back_only_that_one():
    """13 Dec 2026, a live call: a reply nobody heard was taken out, then the user's carrying on
    took back "the last turn", which was by then the one before it. The first exchange vanished."""
    conversation = Conversation("s")
    conversation.add_turn("Hey, can you hear me?", "Yes, I can.")
    unheard = conversation.add_turn("My order number is...", "Please give me your order number.")
    conversation.revise_reply(unheard, "")      # heard none of it: it leaves, its words carry on
    assert conversation.retract_turn(unheard) is None  # already gone: nothing else is taken back
    assert [(m.role, m.content) for m in conversation.messages_for("I forgot it.")][1:] == [
        ("user", "Hey, can you hear me?"), ("assistant", "Yes, I can."),
        ("user", "My order number is... I forgot it.")]


def test_taking_back_a_stored_turn_carries_its_words():
    conversation = Conversation("s")
    conversation.add_turn("One.", "First.")
    second = conversation.add_turn("Two", "Second.")
    assert conversation.retract_turn(second) == "Two"
    assert conversation.retract_turn(None) is None
    assert [m.content for m in conversation.messages_for("and three.")][1:] == ["One.", "First.", "Two and three."]

