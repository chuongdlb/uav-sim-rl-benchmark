"""Stage 12: contact-free course completion on S4/S6/S7 (ablation_eval step_contact / course_done_nocontact)."""
from ablation_eval import step_contact, course_done_nocontact


def _episode_contact(infos):
    """What the evaluator's loop computes: contact on ANY step."""
    ep = False
    for i in infos:
        if step_contact(i):
            ep = True
    return ep


def test_contact_on_a_middle_step_is_seen_even_if_the_last_step_is_clean():
    infos = [{}, {"collision": False}, {"collision": True}, {}, {"collision": False}]
    assert _episode_contact(infos) is True
    assert step_contact(infos[-1]) is False          # what the last-step reading alone would say


def test_both_contact_keys_and_non_dict_info():
    assert step_contact({"obstacle_collision": 1}) is True
    assert step_contact({"collision": 0, "obstacle_collision": 0}) is False
    assert step_contact(None) is False and step_contact([]) is False


def test_completed_course_with_contact_does_not_count():
    assert course_done_nocontact((5, 5), ep_contact=True) is False
    assert course_done_nocontact((5, 5), ep_contact=False) is True


def test_incomplete_or_unknown_course_never_counts():
    assert course_done_nocontact((4, 5), ep_contact=False) is False
    assert course_done_nocontact(None, ep_contact=False) is False
    assert course_done_nocontact((6, 5), ep_contact=False) is True   # index runs one past the last entry
