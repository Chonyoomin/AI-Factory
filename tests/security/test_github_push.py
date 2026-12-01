from pathlib import Path

import pytest

from factory.config import FactoryError, Settings
from factory.github_push import (
    ExposureCheck,
    GitHubGit,
    GitHubPushAgent,
    PushPolicy,
    publish_branch,
)
from factory.persistence import Project, Store
from factory.security import Git, digest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def repository(tmp_path):
    git = Git(tmp_path.resolve())
    git.call("init", "-b", "codex/candidate")
    git.call("remote", "add", "origin", "https://github.com/operator/factory.git")
    return git


def commit_file(git, path, content, message="Fixture revision"):
    target = git.root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    git.call("add", "-f", "--", path)
    git.call("commit", "-m", message)
    return git.call("rev-parse", "HEAD").decode().strip()


def test_secret_in_removed_commit_blocks_push_without_echoing_value(repository):
    base = commit_file(repository, "README.md", b"Public baseline\n")
    value = "gh" + "p_" + "a" * 32
    commit_file(repository, "notes.txt", f"credential {value}\n".encode())
    repository.call("rm", "--", "notes.txt")
    repository.call("commit", "-m", "Remove notes")
    head = repository.call("rev-parse", "HEAD").decode().strip()
    with pytest.raises(FactoryError, match="possible credential") as error:
        ExposureCheck(PushPolicy.load(ROOT)).check(repository, head, base)
    assert value not in str(error.value)


def test_credential_detection_ignores_source_expressions_and_checks_assignments():
    check = ExposureCheck(PushPolicy.load(ROOT))
    assert check.reason("CREDENTIAL_PATTERN = re.compile(") is None
    assert check.reason((ROOT / ".env.example").read_text(encoding="utf-8")) is None
    assert check.reason("max_tokens = request.max_output_tokens") is None
    assert check.reason('credential_env="FIXTURE_TOKEN"') is None
    assert check.reason("PASSWORD=" + "a-synthetic-secret") == "possible credential"


def test_email_addresses_block_outgoing_history_without_echoing_them(repository):
    base = commit_file(repository, "README.md", b"Baseline\n")
    address = "release-check" + "@mail." + "example.org"
    head = commit_file(repository, "notes.txt", address.encode())
    check = ExposureCheck(PushPolicy.load(ROOT))
    with pytest.raises(FactoryError, match="possible personal email address") as error:
        check.check(repository, head, base)
    assert address not in str(error.value)
    repository.call("rm", "--", "notes.txt")
    repository.call("commit", "-m", "Remove notes")
    previous = repository.call("rev-parse", "HEAD").decode().strip()
    repository.call("commit", "--allow-empty", "--author", f"Fixture <{address}>", "-m", "Edit")
    head = repository.call("rev-parse", "HEAD").decode().strip()
    with pytest.raises(FactoryError, match="exposure in metadata") as error:
        check.check(repository, head, previous)
    assert address not in str(error.value)


def test_prd_paths_block_even_with_binary_approval(repository):
    base = commit_file(repository, "README.md", b"Baseline\n")
    content = b"private input\0"
    path = "PRD/requirements.pdf"
    head = commit_file(repository, path, content)
    policy = PushPolicy.load(ROOT)
    policy.approved_binaries[path] = digest(content)
    with pytest.raises(FactoryError, match="private or ignored path"):
        ExposureCheck(policy).check(repository, head, base)


def test_force_added_ignored_file_and_private_marker_block_push(repository):
    base = commit_file(repository, ".gitignore", b"local-only.txt\n")
    head = commit_file(repository, "local-only.txt", b"Notes\n")
    check = ExposureCheck(PushPolicy.load(ROOT))
    with pytest.raises(FactoryError, match="private or ignored path"):
        check.check(repository, head, base)
    head = commit_file(repository, ".gitignore", b"# Remove the old ignore rule\n")
    with pytest.raises(FactoryError, match="private or ignored path"):
        check.check(repository, head, base)
    previous = head
    head = commit_file(repository, "notes.txt", b"# DO_NOT_PUBLISH\nNotes\n")
    with pytest.raises(FactoryError, match="private content marker"):
        check.check(repository, head, previous)


def test_policy_blocks_private_state_and_requires_exact_reviewed_binary(repository):
    base = commit_file(repository, ".env.example", b"API_KEY=<provide-a-key>\n")
    content = b"\x00opaque fixture"
    head = commit_file(repository, "fixtures/raw.bin", content)
    policy = PushPolicy.load(ROOT)
    with pytest.raises(FactoryError, match="binary requires"):
        ExposureCheck(policy).check(repository, head, base)
    policy.approved_binaries["fixtures/raw.bin"] = digest(content)
    assert ExposureCheck(policy).check(repository, head, None) == 2
    new_head = commit_file(repository, "src/private/settings.txt", b"Local configuration\n")
    with pytest.raises(FactoryError, match="private or ignored path"):
        ExposureCheck(policy).check(repository, new_head, head)


def test_agent_requires_exact_approval_and_sends_only_the_approved_git_ref(
    repository, tmp_path, monkeypatch
):
    branch = "refs/heads/codex/candidate"
    base = commit_file(repository, "README.md", b"Public baseline\n")
    head = commit_file(
        repository, "src/main.py", b"print('hello')\n", "Factory task T1\n\nFactory-Approval: exact"
    )
    store = Store(tmp_path / "state")
    project = Project(
        id="demo",
        workspace=str(repository.root),
        branch=branch,
        head=head,
        stage="checkpoint",
        status="waiting",
        gate="checkpoint",
        task_index=1,
        budget_microusd=0,
    )
    store.register(
        project,
        {
            "TASKS.json": [
                {
                    "task_id": "T1",
                    "requirement_ids": ["R1"],
                    "objective": "Public CLI",
                    "dependencies": [],
                    "allowed_paths": ["src/", "tests/"],
                    "acceptance_criteria": ["Runs"],
                    "validation_commands": [["pytest"]],
                }
            ],
            "T1-checkpoint.json": {"commit": head},
            "approval-checkpoint.json": {
                "gate": "checkpoint",
                "approved": True,
                "actor": "operator",
                "fingerprint": "exact",
            },
        },
    )
    calls = []
    fixture_remote = tmp_path / "remote.git"
    fixture_remote.mkdir()
    Git(fixture_remote).call("init", "--bare")
    repository.call("push", str(fixture_remote), f"{base}:{branch}")
    repository.call("push", str(fixture_remote), f"{base}:refs/heads/main")

    def network(self, *args):
        calls.append(args)
        if "push" in args:
            assert f"{head}:{branch}" in args
            assert f"--force-with-lease={branch}:{base}" in args
            assert "--no-follow-tags" in args
        return self.call(*(str(fixture_remote) if arg == "origin" else arg for arg in args))

    monkeypatch.setattr(GitHubGit, "network", network)
    agent = GitHubPushAgent(Settings(ROOT), store)
    with pytest.raises(FactoryError, match="completed and approved"):
        agent.publish(project, "operator/factory")
    assert not calls
    project.status = "complete"
    project.gate = None
    with pytest.raises(FactoryError, match="does not match"):
        agent.publish(project, "someone-else/factory")
    assert not calls
    result = agent.publish(project, "operator/factory")
    assert result["scanned_commits"] == 1
    assert result["merge_status"] == "conflict_free"
    assert result["merge_target_commit"] == base
    assert agent.publish(project, "operator/factory")["scanned_commits"] == 0
    assert sum("push" in call for call in calls) == 1
    assert Git(fixture_remote).call("rev-parse", branch).decode().strip() == head


def test_new_branch_reports_merge_conflict_without_updating_main(repository, tmp_path, monkeypatch):
    commit_file(repository, "baseline.bin", b"\x00existing GitHub content")
    base = commit_file(repository, "README.md", b"Baseline\n")
    head = commit_file(repository, "README.md", b"Candidate edit\n")
    repository.call("switch", "-c", "main", base)
    main = commit_file(repository, "README.md", b"Other edit on main\n")
    repository.call("switch", "codex/candidate")
    local_remote = tmp_path / "remote.git"
    local_remote.mkdir()
    remote = Git(local_remote)
    remote.call("init", "--bare")
    repository.call("push", str(local_remote), f"{main}:refs/heads/main")

    def network(self, *args):
        return self.call(*(str(local_remote) if arg == "origin" else arg for arg in args))

    monkeypatch.setattr(GitHubGit, "network", network)
    github = GitHubGit(repository.root)
    policy = PushPolicy.load(ROOT)
    with pytest.raises(FactoryError, match="separate candidate branch"):
        publish_branch(github, main, "refs/heads/main", "operator/factory", policy)
    result = publish_branch(github, head, "refs/heads/codex/candidate", "operator/factory", policy)
    assert result["merge_status"] == "conflicts"
    assert result["scanned_commits"] == 1
    assert remote.call("rev-parse", "refs/heads/main").decode().strip() == main
    assert remote.call("rev-parse", "refs/heads/codex/candidate").decode().strip() == head
