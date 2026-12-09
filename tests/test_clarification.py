import unittest

from model.clarification import valid_questions
from utils.enums import QuestionType
from utils.models import ClarificationQuestion


class ClarificationTests(unittest.TestCase):
    def question(self, identifier, text, options):
        return ClarificationQuestion(id=identifier, question=text,
                                     question_type=QuestionType.SINGLE_CHOICE,
                                     options=options)

    def test_semantically_reviewed_questions_are_not_keyword_filtered(self):
        questions = [self.question('a', 'Is comparing these two metrics part of your objective?', ['Yes', 'No']),
                     self.question('b', 'Is the study limited to a named data source?', ['Yes', 'No'])]
        self.assertEqual(valid_questions(questions), questions)

    def test_structure_and_duplicates(self):
        questions = [self.question('a', 'Which population?', [' MLB ', 'mlb', 'MiLB']),
                     self.question('b', '  WHICH  population? ', ['A', 'B']),
                     self.question('a', 'Different question?', ['A', 'B']),
                     self.question('c', 'Invalid choices?', ['A', 'a']),
                     self.question(' ', 'Missing ID?', ['A', 'B'])]
        result = valid_questions(questions)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].options, ['MLB', 'MiLB'])

    def test_empty_questions_are_valid(self):
        self.assertEqual(valid_questions([]), [])

    def test_maximum_four(self):
        self.assertEqual(len(valid_questions([self.question(str(i), f'Question {i}?', ['A', 'B']) for i in range(6)])), 4)
