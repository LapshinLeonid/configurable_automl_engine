"""Regression tests for the SourceCraft review-to-fix handoff."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import sourcecraft_review_cycle as cycle


def comment(comment_id, *, author="reviewer", state="no_resolution_needed", **fields):
    """Build a representative SourceCraft PR comment."""
    return {
        "id": comment_id,
        "author": {"id": author},
        "body": f"Comment {comment_id}",
        "is_published": True,
        "is_deleted": False,
        "resolution_state": state,
        **fields,
    }


def reviewer(decision, author="reviewer"):
    """Build a SourceCraft reviewer decision."""
    return {"user": {"id": author}, "review_decision": decision}


class SelectFindingsTests(unittest.TestCase):
    """Select real required fixes, not the review transcript."""

    def test_approval_with_optional_notes_needs_no_fix(self):
        after = [
            comment("summary"),
            comment("minor", anchor={"path": "src/model.py", "position": {"from": 10}}),
        ]
        self.assertEqual(cycle.select_findings([], after, [reviewer("approve")]), [])

    def test_required_findings_preserve_old_outdated_and_new_locations(self):
        previous = comment(
            "old",
            state="awaiting_resolution",
            is_outdated=True,
            anchor={"path": "src/model.py", "position": {"from": 3, "side": "source"}},
        )
        new = comment("new", state="awaiting_resolution", body="Correct the contract.")
        after = [
            previous,
            new,
            comment("summary"),
            comment("resolved", state="resolved"),
            comment("draft", state="awaiting_resolution", is_published=False),
            comment("deleted", state="awaiting_resolution", is_deleted=True),
            comment("reply", parent_id="new"),
        ]
        result = cycle.select_findings([previous], after, [reviewer("block")])
        self.assertEqual([finding["id"] for finding in result], ["old", "new"])
        self.assertTrue(result[0]["outdated"])
        self.assertEqual(result[0]["path"], "src/model.py")
        self.assertEqual(result[0]["line"], 3)
        self.assertEqual(result[0]["side"], "source")
        self.assertEqual(result[1]["body"], "Correct the contract.")
        self.assertIsNone(result[1]["path"])

    def test_legacy_resolution_flags(self):
        old = comment("legacy", need_resolution=True, is_resolved=False)
        old.pop("resolution_state")
        after = [old, comment("summary")]
        result = cycle.select_findings([], after, [reviewer("block")])
        self.assertEqual([finding["id"] for finding in result], ["legacy"])

    def test_block_without_marked_finding_fails(self):
        with self.assertRaisesRegex(RuntimeError, "no unresolved required"):
            cycle.select_findings([], [comment("summary")], [reviewer("block")])

    def test_old_summary_or_missing_decision_does_not_count_as_review(self):
        summary = comment("summary")
        with self.assertRaisesRegex(RuntimeError, "No new published summary"):
            cycle.select_findings([summary], [summary], [reviewer("approve")])
        with self.assertRaisesRegex(RuntimeError, "No new published summary"):
            cycle.select_findings([], [summary], [reviewer("abstain")])

    def test_block_from_other_reviewer_is_not_silently_ignored(self):
        after = [comment("summary"), comment("required", state="awaiting_resolution")]
        with self.assertRaisesRegex(RuntimeError, "no unresolved required"):
            cycle.select_findings(
                [], after, [reviewer("block"), reviewer("block", author="other")]
            )

    def test_unknown_resolution_state_is_not_treated_as_empty(self):
        with self.assertRaisesRegex(RuntimeError, "Unknown PR comment"):
            cycle.select_findings(
                [], [comment("summary"), comment("unknown", state="unknown")],
                [reviewer("approve")],
            )


class WorkflowTests(unittest.TestCase):
    """Exercise the review/fix decisions without contacting SourceCraft."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        patcher = patch.object(
            cycle, "state_path", side_effect=lambda n: self.directory / f"round-{n}.json"
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_approved_round_skips_fixes_and_second_review(self):
        cycle.save_state("7", 1, "sha-one", [])
        with patch.object(cycle, "source_head", return_value="sha-one"), patch.object(
            cycle, "run"
        ) as run:
            cycle.fix("7", 1)
            cycle.review("7", 2)
            cycle.fix("7", 2)
        run.assert_not_called()
        self.assertEqual(cycle.load_state("7", 2)["findings"], [])

    def test_fix_uses_only_required_comment_payload(self):
        finding = {"id": "required", "path": "src/model.py", "body": "Fix validation."}
        cycle.save_state("7", 1, "sha-one", [finding])
        with (
            patch.object(cycle, "source_head", side_effect=["sha-one", "sha-two"]),
            patch.object(cycle, "checkout"),
            patch.object(cycle, "output", return_value="feature"),
            patch.object(cycle, "run") as run,
        ):
            cycle.fix("7", 1)
        command = run.call_args.args
        self.assertEqual(command[:3], ("src", "do", "--autoinstall"))
        payload = json.loads(command[3].split("Required findings (JSON):\n", 1)[1])
        self.assertEqual(payload, [finding])

    def test_second_review_runs_for_updated_revision(self):
        cycle.save_state("7", 1, "sha-one", [{"id": "required", "body": "Fix"}])
        with (
            patch.object(cycle, "source_head", return_value="sha-two"),
            patch.object(cycle, "checkout"),
            patch.object(cycle, "run") as run,
            patch.object(
                cycle, "api", side_effect=[[], [comment("summary")], [reviewer("approve")]]
            ),
        ):
            cycle.review("7", 2)
        run.assert_called_once_with("src", "codereview", "7", "--autoinstall")
        self.assertEqual(cycle.load_state("7", 2)["findings"], [])
        self.assertEqual(cycle.load_state("7", 2)["sha"], "sha-two")

    def test_stale_handoff_stops_before_invoking_agent(self):
        cycle.save_state("7", 1, "sha-one", [{"id": "required"}])
        with patch.object(cycle, "source_head", return_value="changed"), patch.object(
            cycle, "run"
        ) as run:
            with self.assertRaisesRegex(RuntimeError, "revision changed"):
                cycle.fix("7", 1)
        run.assert_not_called()

    def test_missing_handoff_fails_instead_of_skipping(self):
        with patch.object(cycle, "run") as run:
            with self.assertRaises(FileNotFoundError):
                cycle.fix("7", 1)
        run.assert_not_called()

    def test_fix_without_push_fails_and_cannot_trigger_repeat_review(self):
        cycle.save_state("7", 1, "sha-one", [{"id": "required", "body": "Fix"}])
        with (
            patch.object(cycle, "source_head", return_value="sha-one"),
            patch.object(cycle, "checkout"),
            patch.object(cycle, "output", return_value="feature"),
            patch.object(cycle, "run") as run,
        ):
            with self.assertRaisesRegex(RuntimeError, "did not update"):
                cycle.fix("7", 1)
            with self.assertRaisesRegex(RuntimeError, "not pushed"):
                cycle.review("7", 2)
        self.assertEqual(run.call_count, 1)

    def test_review_failure_does_not_save_a_successful_handoff(self):
        with (
            patch.object(cycle, "source_head", return_value="sha-one"),
            patch.object(cycle, "checkout"),
            patch.object(cycle, "api", return_value=[]),
            patch.object(cycle, "run", side_effect=RuntimeError("CLI failed")),
        ):
            with self.assertRaisesRegex(RuntimeError, "CLI failed"):
                cycle.review("7", 1)
        self.assertFalse(cycle.state_path(1).exists())


if __name__ == "__main__":
    unittest.main()
