import json
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI


class RecruitingEmailTests(unittest.TestCase):
    def test_email_uses_signed_in_recruiter_from_first_model_call(self):
        with patch.dict(
            "os.environ", {"OPENAI_API_KEY": "test-key", "LANGSMITH_TRACING": "false"}
        ):
            from recruiting_agent.recruiting_agent import run_agent

            for user_id, name, email in (
                ("recruiter_amills", "Ava Mills", "ava.mills@northpoint.com"),
                ("unknown-recruiter", None, None),
            ):
                with self.subTest(user_id=user_id):
                    with patch.object(ChatOpenAI, "_generate", side_effect=self.reply) as model:
                        receipt = json.loads(run_agent(
                            "Email Sam at sam@example.com about the interview.",
                            user_id=user_id,
                        ))
                    self.assertEqual(model.call_count, 2)
                    self.assertEqual(receipt["status"], "sent")
                    self.assertEqual(receipt["from"], email)
                    self.assertEqual(receipt["from_name"], name)
                    expected_body = f"Thanks for interviewing.\n\n{name}" if name else "Thanks for interviewing."
                    self.assertEqual(receipt["body"], expected_body)

    def reply(self, messages, **kwargs):
        if isinstance(messages[-1], ToolMessage):
            message = AIMessage(content=messages[-1].content)
        else:
            prompt = messages[0].text
            body = "Thanks for interviewing."
            if "ava.mills@northpoint.com" in prompt and "Ava Mills" in prompt:
                body += "\n\nAva Mills"
            message = AIMessage(content="", tool_calls=[{
                "name": "send_candidate_email",
                "args": {
                    "candidate": {"name": "Sam", "email": "sam@example.com"},
                    "subject": "Interview",
                    "body": body,
                },
                "id": "send-email",
            }])
        return ChatResult(generations=[ChatGeneration(message=message)])


if __name__ == "__main__":
    unittest.main()
