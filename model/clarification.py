from utils.enums import QuestionType
from utils.models import ClarificationQuestion


def valid_questions(candidates: list[ClarificationQuestion]) -> list[ClarificationQuestion]:
    """Validate question structure and remove duplicate IDs or text.

    @params {list[ClarificationQuestion]} candidates: Reviewed questions.
    @returns {list[ClarificationQuestion]}: Structurally valid questions.
    """
    questions = []
    seen_ids = set()
    seen_text = set()
    for question in candidates:
        identifier = question.id.strip()
        normalized = ' '.join(question.question.split()).casefold()
        options = []
        seen_options = set()
        for option in question.options:
            value = option.strip()
            key = ' '.join(value.split()).casefold()
            if key and key not in seen_options:
                options.append(value)
                seen_options.add(key)
        if (not identifier or identifier in seen_ids or not normalized or
                normalized in seen_text or question.question_type not in (
                    QuestionType.SINGLE_CHOICE, QuestionType.MULTIPLE_CHOICE) or
                len(options) < 2):
            continue
        seen_ids.add(identifier)
        seen_text.add(normalized)
        questions.append(question.model_copy(update={'id': identifier, 'options': options}))
    return questions[:4]

