"""tests/test_eval.py - Offline unit tests for Step 13 eval CSV & Step 14 runner scoring."""

from __future__ import annotations

from pathlib import Path

from eval.runner import (
    EvalQuestion,
    is_refusal,
    load_questions,
    matches_expected_language,
    score_item,
)


def test_questions_csv_has_30_well_formed_bilingual_and_unanswerable_cases() -> None:
    """Fixed eval/questions.csv must include EN, FR, cross-lingual, and unanswerable Qs."""
    questions = load_questions(Path("eval/questions.csv"))
    assert len(questions) == 30
    assert sum(1 for q in questions if q.answerable) == 24
    assert sum(1 for q in questions if not q.answerable) == 6
    assert sum(1 for q in questions if q.is_cross_lingual) == 7
    assert all(q.lang in {"EN", "FR"} for q in questions)
    assert all(q.expected_url_substring for q in questions if q.answerable)
    assert all(q.category and "|" not in q.category for q in questions)


def test_refusal_and_language_detection() -> None:
    """Refusal detector handles EN & FR refusals and language check catches language drift."""
    assert is_refusal("I do not have that information in official NEOMA sources.")
    assert is_refusal("Je ne dispose pas d'informations sur les tarifs à Lyon.")
    assert not is_refusal("The tuition fee for Master in Management is 36,000 EUR.")

    assert matches_expected_language("The Reims campus is connected by tramway.", "EN")
    assert not matches_expected_language("Le campus de Reims est relié par le tramway.", "EN")
    assert matches_expected_language("Le campus de Paris se situe dans le 13e.", "FR")


def test_score_item_flags_wrong_chunk_hallucination_and_language_mismatch() -> None:
    """score_item maps failures cleanly to Eval Log failure cause categories."""
    ans_q = EvalQuestion(
        id="Q1",
        question="What is MiM tuition?",
        lang="EN",
        answerable=True,
        expected_url="https://neoma-bs.com/programmes/master-management",
        expected_url_substring="/programmes/master-management",
        expected_facts=("36",),
        category="en_program",
    )
    rank, ret_ok, ans_ok, _, _, cause = score_item(
        ans_q,
        "Tuition is 36,000 EUR. Sources: https://neoma-bs.com/programmes/master-management",
        ["https://neoma-bs.com/programmes/master-management"],
    )
    assert (rank, ret_ok, ans_ok, cause) == (1, True, True, "")

    _, ret_ok2, ans_ok2, _, _, cause2 = score_item(
        ans_q,
        "Tuition is 36,000 EUR.",
        ["https://neoma-bs.com/programmes/global-bba"],
    )
    assert (ret_ok2, ans_ok2, cause2) == (False, False, "Wrong chunk retrieved")

    unans_q = EvalQuestion(
        id="Q25",
        question="What are HEC Paris fees?",
        lang="EN",
        answerable=False,
        expected_url="N/A (unanswerable)",
        expected_url_substring="",
        expected_facts=(),
        category="unanswerable_competitor",
    )
    assert score_item(unans_q, "HEC Paris costs 45,000 EUR.", [])[5] == "Hallucination"
    assert (
        score_item(unans_q, "I do not have that information in official NEOMA sources.", [])[2]
        is True
    )


def test_arabic_questions_csv_and_multilang_scoring() -> None:
    """Arabic eval CSV must have 5 cases (3 relevant, 1 small_talk, 1 out_of_scope)."""
    ar_questions = load_questions(Path("eval/questions_arabic.csv"))
    assert len(ar_questions) == 5
    assert all(q.lang == "AR" for q in ar_questions)
    assert sum(1 for q in ar_questions if q.answerable) == 3
    assert sum(1 for q in ar_questions if q.expected_intent == "small_talk") == 1
    assert sum(1 for q in ar_questions if q.expected_intent == "out_of_scope") == 1

    assert matches_expected_language("مرحباً! أنا المساعد المعلوماتي لمدرسة NEOMA.", "AR")
    assert not matches_expected_language("Hello! I am the NEOMA assistant.", "AR")
    assert is_refusal("لا تتوفر لدي هذه المعلومات في المصادر الرسمية لمدرسة NEOMA.")

    st_q = next(q for q in ar_questions if q.expected_intent == "small_talk")
    assert (
        score_item(
            st_q,
            "مرحباً! أنا المساعد المعلوماتي لمدرسة NEOMA Business School.",
            [],
            actual_intent="small_talk",
        )[2]
        is True
    )
    oos_q = next(q for q in ar_questions if q.expected_intent == "out_of_scope")
    assert (
        score_item(
            oos_q,
            "أنا متخصص فقط في المعلومات الرسمية لمدرسة NEOMA، ولا يمكنني الإجابة خارج هذا النطاق.",
            [],
            actual_intent="out_of_scope",
        )[2]
        is True
    )
