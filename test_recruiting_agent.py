import os
import unittest
from unittest.mock import patch

from recruiting_agent import data_service


class SendCandidateEmailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch("dotenv.load_dotenv"),
            patch.dict(os.environ, {
                "OPENAI_API_KEY": "test-key",
                "LANGSMITH_GATEWAY": "false",
                "LANGSMITH_TRACING": "false",
            }),
        ):
            from recruiting_agent.recruiting_agent import send_candidate_email

        cls.send_candidate_email = send_candidate_email
        records = {
            "active": {"email": "active@example.com", "rejected": False},
            "rejected": {"email": "rejected@example.com", "rejected": True},
        }
        cls.enterClassContext(patch.object(data_service, "CANDIDATES", records))

    def send(self, email, **options):
        return self.send_candidate_email.invoke({
            "candidate": {"email": email, **options.pop("candidate", {})},
            "subject": "Interview",
            "body": "Are you available next week?",
            **options,
        })

    def test_rejected_recipient_is_blocked(self):
        for options in (
            {"candidate_id": "rejected"},
            {"candidate": {"candidate_id": "rejected"}},
            {},
            {"candidate_id": "missing"},
            {"candidate_id": "active"},
        ):
            with self.subTest(options=options):
                result = self.send("rejected@example.com", **options)
                self.assertEqual(result["status"], "blocked")
                self.assertIn("Recruiter confirmation is required", result["error"])
                self.assertNotIn("message_id", result)

    def test_confirmed_rejected_recipient_can_be_sent_email(self):
        result = self.send("rejected@example.com", confirm_rejected=True)
        self.assertEqual(result["status"], "sent")
        self.assertTrue(result["message_id"])

    def test_active_and_unmatched_recipients_can_be_sent_email(self):
        for email in ("active@example.com", "other@example.com"):
            with self.subTest(email=email):
                result = self.send(email, candidate_id="rejected")
                self.assertEqual(result["status"], "sent")
                self.assertEqual(result["to"], email)
