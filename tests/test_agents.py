"""
Unit tests for the StackGen Multi-Agent System.

Tests are fully mocked — no real API keys or network calls needed.
Run with: pytest tests/ -v
"""

import pytest
from unittest.mock import MagicMock, patch
from dataclasses import dataclass


# ─────────────────────────────────────────────────────────────────────────────
# Helpers / fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def mock_env(monkeypatch):
    """Inject dummy env vars so config.py doesn't raise on import."""
    monkeypatch.setenv("GROQ_API_KEY",          "test-groq-key")
    monkeypatch.setenv("GITHUB_TOKEN_USER1",    "ghp_test1")
    monkeypatch.setenv("GITHUB_USERNAME_USER1", "aayush-test")
    monkeypatch.setenv("GITHUB_TOKEN_USER2",    "ghp_test2")
    monkeypatch.setenv("GITHUB_USERNAME_USER2", "ashish-test")
    monkeypatch.setenv("LINEAR_API_KEY_USER1",  "lin_test1")
    monkeypatch.setenv("LINEAR_API_KEY_USER2",  "lin_test2")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Orchestrator — scope_check_node
# ─────────────────────────────────────────────────────────────────────────────

class TestScopeCheckNode:

    def _make_llm_response(self, in_scope: bool):
        """Build a mock OpenAI response object."""
        import json
        mock_msg = MagicMock()
        mock_msg.content = json.dumps({"in_scope": in_scope})
        mock_choice = MagicMock()
        mock_choice.message = mock_msg
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]
        return mock_resp

    @patch("agents.orchestrator.client")
    def test_in_scope_github_query(self, mock_client):
        mock_client.chat.completions.create.return_value = self._make_llm_response(True)
        from agents.orchestrator import scope_check_node
        result = scope_check_node("Show me Aayush's open pull requests")
        assert result.in_scope is True

    @patch("agents.orchestrator.client")
    def test_out_of_scope_query(self, mock_client):
        mock_client.chat.completions.create.return_value = self._make_llm_response(False)
        from agents.orchestrator import scope_check_node
        result = scope_check_node("What is the weather today?")
        assert result.in_scope is False

    @patch("agents.orchestrator.client")
    def test_in_scope_linear_query(self, mock_client):
        mock_client.chat.completions.create.return_value = self._make_llm_response(True)
        from agents.orchestrator import scope_check_node
        result = scope_check_node("What issues are assigned to Ashish in Linear?")
        assert result.in_scope is True


# ─────────────────────────────────────────────────────────────────────────────
# 2. Orchestrator — info_extractor_node
# ─────────────────────────────────────────────────────────────────────────────

class TestInfoExtractorNode:

    def _make_llm_response(self, payload: dict):
        import json
        mock_msg = MagicMock()
        mock_msg.content = json.dumps(payload)
        mock_choice = MagicMock()
        mock_choice.message = mock_msg
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]
        return mock_resp

    @patch("agents.orchestrator.client")
    def test_full_extraction(self, mock_client):
        mock_client.chat.completions.create.return_value = self._make_llm_response({
            "platform": "github", "user": "Aayush",
            "intent": "open_prs", "missing_info": None, "reasoning": "Clear query"
        })
        from agents.orchestrator import info_extractor_node
        result = info_extractor_node("Show me Aayush's open PRs on GitHub")
        assert result.platform == "github"
        assert result.user == "Aayush"
        assert result.intent == "open_prs"
        assert result.missing_info is None

    @patch("agents.orchestrator.client")
    def test_missing_user(self, mock_client):
        mock_client.chat.completions.create.return_value = self._make_llm_response({
            "platform": "github", "user": None,
            "intent": "open_prs", "missing_info": "user", "reasoning": "No user named"
        })
        from agents.orchestrator import info_extractor_node
        result = info_extractor_node("Show me open pull requests on GitHub")
        assert result.user is None
        assert result.missing_info == "user"

    @patch("agents.orchestrator.client")
    def test_ambiguous_issues_platform(self, mock_client):
        mock_client.chat.completions.create.return_value = self._make_llm_response({
            "platform": None, "user": "Aayush",
            "intent": "issues", "missing_info": "platform",
            "reasoning": "Both GitHub and Linear have issues"
        })
        from agents.orchestrator import info_extractor_node
        result = info_extractor_node("What are Aayush's issues?")
        assert result.platform is None
        assert "platform" in result.missing_info


# ─────────────────────────────────────────────────────────────────────────────
# 3. Orchestrator — clarification_node
# ─────────────────────────────────────────────────────────────────────────────

class TestClarificationNode:

    def test_clarification_message_contains_missing_field(self):
        from agents.orchestrator import clarification_node
        msg = clarification_node("user")
        assert "user" in msg.lower()

    def test_clarification_message_is_string(self):
        from agents.orchestrator import clarification_node
        result = clarification_node("platform, user")
        assert isinstance(result, str)
        assert len(result) > 0


# ─────────────────────────────────────────────────────────────────────────────
# 4. GitHub Agent — run()
# ─────────────────────────────────────────────────────────────────────────────

class TestGithubAgent:

    @patch("agents.github_agent.get_open_prs")
    def test_open_prs_returned(self, mock_get_prs):
        mock_get_prs.return_value = [
            {"title": "Fix login bug", "number": 42, "repo": "aayush/app", "url": "http://gh.com/42"}
        ]
        from agents.github_agent import run
        result = run(user="Aayush", intent="open_prs")
        assert "Fix login bug" in result
        assert "#42" in result

    @patch("agents.github_agent.get_open_prs")
    def test_no_open_prs(self, mock_get_prs):
        mock_get_prs.return_value = []
        from agents.github_agent import run
        result = run(user="Aayush", intent="open_prs")
        assert "no open pull requests" in result.lower()

    @patch("agents.github_agent.get_stars")
    def test_stars(self, mock_get_stars):
        mock_get_stars.return_value = 17
        from agents.github_agent import run
        result = run(user="Aayush", intent="stars")
        assert "17" in result

    def test_unknown_user_returns_error(self):
        from agents.github_agent import run
        result = run(user="Charlie", intent="open_prs")
        assert "don't know" in result.lower()

    def test_unknown_intent_returns_fallback(self):
        from agents.github_agent import run
        # Patch credentials to avoid KeyError
        with patch("agents.github_agent.USERS", {
            "github": {"Aayush": {"token": "t", "username": "u"}}
        }):
            with patch("agents.github_agent.get_open_prs"):
                result = run(user="Aayush", intent="unknown_intent")
                assert "not sure" in result.lower()


# ─────────────────────────────────────────────────────────────────────────────
# 5. Linear Agent — run()
# ─────────────────────────────────────────────────────────────────────────────

class TestLinearAgent:

    @patch("agents.linear_agent.get_assigned_issues")
    def test_issues_returned(self, mock_issues):
        mock_issues.return_value = [
            {"id": "ENG-42", "title": "Fix auth", "status": "In Progress",
             "team": "Engineering", "priority": "High"}
        ]
        from agents.linear_agent import run
        result = run(intent="issues", user="Aayush")
        assert "ENG-42" in result
        assert "Fix auth" in result

    @patch("agents.linear_agent.get_assigned_issues")
    def test_no_issues(self, mock_issues):
        mock_issues.return_value = []
        from agents.linear_agent import run
        result = run(intent="issues", user="Aayush")
        assert "no open issues" in result.lower()

    def test_unknown_user(self):
        from agents.linear_agent import run
        result = run(intent="issues", user="Charlie")
        assert "don't know" in result.lower()


# ─────────────────────────────────────────────────────────────────────────────
# 6. GitHub Tools — formatting helpers
# ─────────────────────────────────────────────────────────────────────────────

class TestGithubTools:

    @patch("tools.github_tools.Github")
    def test_get_stars_sums_correctly(self, mock_github_cls):
        mock_repo1 = MagicMock(); mock_repo1.stargazers_count = 5
        mock_repo2 = MagicMock(); mock_repo2.stargazers_count = 12
        mock_user = MagicMock()
        mock_user.get_repos.return_value = [mock_repo1, mock_repo2]
        mock_github_cls.return_value.get_user.return_value = mock_user

        from tools.github_tools import get_stars
        total = get_stars("fake-token", "aayush")
        assert total == 17

    @patch("tools.github_tools.Github")
    def test_get_repos_maps_fields(self, mock_github_cls):
        mock_repo = MagicMock()
        mock_repo.full_name = "aayush/project"
        mock_repo.description = "My project"
        mock_repo.stargazers_count = 3
        mock_repo.language = "Python"
        mock_repo.html_url = "https://github.com/aayush/project"
        mock_user = MagicMock()
        mock_user.get_repos.return_value = [mock_repo]
        mock_github_cls.return_value.get_user.return_value = mock_user

        from tools.github_tools import get_repos
        result = get_repos("fake-token", "aayush")
        assert len(result) == 1
        assert result[0]["name"] == "aayush/project"
        assert result[0]["stars"] == 3


# ─────────────────────────────────────────────────────────────────────────────
# 7. Linear Tools — _run_query error handling
# ─────────────────────────────────────────────────────────────────────────────

class TestLinearTools:

    @patch("tools.linear_tools.requests.post")
    def test_run_query_raises_on_graphql_error(self, mock_post):
        mock_post.return_value.json.return_value = {
            "errors": [{"message": "Unauthorized"}]
        }
        mock_post.return_value.raise_for_status = MagicMock()
        from tools.linear_tools import _run_query
        with pytest.raises(ValueError, match="Linear API error"):
            _run_query("bad-key", "{ viewer { name } }")

    @patch("tools.linear_tools.requests.post")
    def test_priority_label_mapping(self, _):
        from tools.linear_tools import _priority_label
        assert _priority_label(0) == "No priority"
        assert _priority_label(1) == "Urgent"
        assert _priority_label(4) == "Low"
        assert _priority_label(99) == "Unknown"
