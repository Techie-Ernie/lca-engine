import json
import os
import unittest
from unittest.mock import patch

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI


class RecruitingTrace(BaseCallbackHandler):
    def on_chain_start(
        self, serialized, inputs, *, parent_run_id=None, name=None, **kwargs
    ):
        if parent_run_id is None:
            self.run_name = name

    def on_tool_start(self, serialized, input_str, *, metadata=None, **kwargs):
        self.tool_metadata = metadata


class RecruitingAgentTests(unittest.TestCase):
    def test_email_flow_uses_recruiting_tools_and_metadata(self):
        with patch.dict(
            os.environ, {"OPENAI_API_KEY": "test", "LANGSMITH_TRACING": "false"}
        ):
            from recruiting_agent import recruiting_agent as agent

        expected_tools = {
            "lookup_job_posting",
            "build_candidate_profile",
            "get_candidate",
            "send_candidate_email",
            "score_candidate",
            "add_candidate_skill",
            "get_current_recruiter",
        }
        calls = []

        def generate(messages, **kwargs):
            calls.append(kwargs["tools"])
            step = len(calls)
            if step == 1:
                name, args = "get_current_recruiter", {}
            elif step == 2:
                recruiter = json.loads(messages[-1].content)["recruiter"]
                self.assertEqual(
                    recruiter, agent.data_service.get_recruiter("recruiter_amills")
                )
                name, args = "get_candidate", {"candidate_id": "CAND-12853"}
            elif step == 3:
                candidate = json.loads(messages[-1].content)["candidate"]
                self.assertEqual(candidate["candidate_id"], "CAND-12853")
                name = "send_candidate_email"
                args = {
                    "candidate": candidate,
                    "subject": "Onsite interview",
                    "body": "Are you available next week?",
                }
            else:
                email = json.loads(messages[-1].content)
                self.assertEqual(email["status"], "sent")
                self.assertEqual(
                    email["from"],
                    agent.data_service.get_recruiter("recruiter_amills")["email"],
                )
                self.assertEqual(
                    email["to"],
                    agent.data_service.get_candidate_record("CAND-12853")["email"],
                )
                return ChatResult(
                    generations=[
                        ChatGeneration(message=AIMessage(content="Email sent."))
                    ]
                )
            message = AIMessage(
                content="", tool_calls=[{"name": name, "args": args, "id": str(step)}]
            )
            return ChatResult(generations=[ChatGeneration(message=message)])

        trace = RecruitingTrace()
        trace.raise_error = True
        with patch.object(ChatOpenAI, "_generate", side_effect=generate):
            with patch.dict(os.environ, {"LANGSMITH_TRACING": "false"}):
                from langchain_core.tracers.context import register_configure_hook
                from contextvars import ContextVar

                callback = ContextVar("recruiting_test_callback", default=None)
                register_configure_hook(callback, False)
                token = callback.set(trace)
                try:
                    reply = agent.run_agent(
                        "Can you email CAND-12853 to schedule their onsite interview for next week?",
                        user_id="recruiter_amills",
                        thread_id="email-test",
                        environment="test",
                    )
                finally:
                    callback.reset(token)

        self.assertEqual(reply, "Email sent.")
        self.assertEqual(len(calls), 4)
        for schemas in calls:
            self.assertCountEqual(
                [tool["function"]["name"] for tool in schemas], expected_tools
            )
        self.assertEqual(trace.run_name, "Recruiting Assistant")
        self.assertEqual(trace.tool_metadata["thread_id"], "email-test")
        self.assertEqual(trace.tool_metadata["user_id"], "recruiter_amills")
        self.assertEqual(trace.tool_metadata["environment"], "test")
