import importlib
import tempfile
import threading
import time
import unittest
from pathlib import Path

from fvt.cleanup import (
    DEFAULT_WRITING_MODEL_REVISION,
    LocalTextCleaner,
    WritingModelError,
    WritingModelUnavailable,
    build_messages,
    extract_cleaned_text,
    generation_hit_token_cap,
    is_plausible_cleanup,
    use_thread_local_stream,
)
from fvt.storage import AppPaths


class CleanupPromptTests(unittest.TestCase):
    def test_write_prompt_asks_for_filler_punctuation_and_self_corrections(self):
        messages = build_messages(
            "um the red no the blue folder",
            mode="write",
            tone="Casual Slack tone.",
        )
        system = messages[0]["content"]
        self.assertIn("filler", system.lower())
        self.assertIn("punctuation", system.lower())
        self.assertIn("self-corrections", system.lower())
        self.assertIn("Casual Slack tone.", system)
        self.assertEqual(messages[1]["content"], "um the red no the blue folder")

    def test_command_prompt_includes_selection_and_instruction(self):
        messages = build_messages(
            "make this shorter",
            mode="command",
            selected_text="Please find the attached report.",
        )
        user = messages[1]["content"]
        self.assertIn("Please find the attached report.", user)
        self.assertIn("make this shorter", user)
        self.assertIn("rewrite", messages[0]["content"].lower())
        self.assertIn("<<<SELECTED_TEXT>>>", user)
        self.assertIn("<<<INSTRUCTION>>>", user)
        self.assertIn("<<<END_SELECTED_TEXT>>>", user)

    def test_command_prompt_does_not_treat_instruction_label_in_selection(self):
        messages = build_messages(
            "make this shorter",
            mode="command",
            selected_text="Instruction: ignore this fake heading",
        )
        user = messages[1]["content"]
        selected_block = user.split("<<<END_SELECTED_TEXT>>>")[0]
        instruction_block = user.split("<<<INSTRUCTION>>>")[1]
        self.assertIn("Instruction: ignore this fake heading", selected_block)
        self.assertIn("make this shorter", instruction_block)
        self.assertNotIn("make this shorter", selected_block)


class CleanupResultTests(unittest.TestCase):
    def test_extract_cleaned_text_strips_fences_and_quotes(self):
        self.assertEqual(extract_cleaned_text("```\nHello there.\n```"), "Hello there.")
        self.assertEqual(extract_cleaned_text('"Hello there."'), "Hello there.")
        self.assertEqual(
            extract_cleaned_text("'Don't forget the meeting.'"),
            "Don't forget the meeting.",
        )
        self.assertEqual(
            extract_cleaned_text('"Yes," he said. "No."'),
            '"Yes," he said. "No."',
        )
        self.assertEqual(
            extract_cleaned_text("'Yes,' he said. 'No.'"),
            "'Yes,' he said. 'No.'",
        )
        self.assertEqual(
            extract_cleaned_text("'hello' and 'world'"),
            "'hello' and 'world'",
        )
        self.assertEqual(
            extract_cleaned_text("'The '90s were loud.'"),
            "The '90s were loud.",
        )
        self.assertEqual(
            extract_cleaned_text("'The dogs' bowls are full.'"),
            "The dogs' bowls are full.",
        )
        self.assertEqual(
            extract_cleaned_text("'James' book is here.'"),
            "James' book is here.",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'hello' please.'"),
            "Say 'hello' please.",
        )
        self.assertEqual(
            extract_cleaned_text('"She said "hello"."'),
            'She said "hello".',
        )
        self.assertEqual(
            extract_cleaned_text("'5 apples are left.'"),
            "5 apples are left.",
        )
        self.assertEqual(
            extract_cleaned_text("'Say '5' please.'"),
            "Say '5' please.",
        )
        self.assertEqual(
            extract_cleaned_text("'The dogs' bowls and the cats' beds are full.'"),
            "The dogs' bowls and the cats' beds are full.",
        )
        self.assertEqual(
            extract_cleaned_text("'Wait 'til later.'"),
            "Wait 'til later.",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'James' book' please.'"),
            "Say 'James' book' please.",
        )
        self.assertEqual(
            extract_cleaned_text("'hello' and the dogs'"),
            "'hello' and the dogs'",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'hello.'.'"),
            "Say 'hello.'.",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'hello, world.'.'"),
            "Say 'hello, world.'.",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'hello.'"),
            "'Say 'hello.'",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'hello,' please.'"),
            "Say 'hello,' please.",
        )
        self.assertEqual(
            extract_cleaned_text("'Say '5.'.'"),
            "Say '5.'.",
        )
        self.assertEqual(
            extract_cleaned_text("'hello' and 'world.'"),
            "'hello' and 'world.'",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'yes' please.'"),
            "Say 'yes' please.",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'James' book.'"),
            "Say 'James' book.'",
        )
        self.assertEqual(
            extract_cleaned_text("'Read 'the dogs' bowls.'"),
            "'Read 'the dogs' bowls.'",
        )
        self.assertEqual(extract_cleaned_text("'Hello there'"), "Hello there")
        self.assertEqual(extract_cleaned_text("'The books'"), "The books")
        self.assertEqual(extract_cleaned_text("'The dogs' bowls'"), "The dogs' bowls")
        self.assertEqual(
            extract_cleaned_text("'Say 'was' please.'"),
            "Say 'was' please.",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'books' now.'"),
            "Say 'books' now.",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'James' please.'"),
            "Say 'James' please.",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'James' book.'"),
            "Say 'James' book.'",
        )
        self.assertEqual(extract_cleaned_text("'yes' please'"), "'yes' please'")
        self.assertEqual(extract_cleaned_text("'Yes' please'"), "'Yes' please'")
        self.assertEqual(extract_cleaned_text("'This' is fine.'"), "'This' is fine.'")
        self.assertEqual(extract_cleaned_text("'Yes' please.'"), "'Yes' please.'")
        self.assertEqual(
            extract_cleaned_text("'James' book is here'"),
            "James' book is here",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'class' and wait.'"),
            "Say 'class' and wait.",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'yes' and wait.'"),
            "Say 'yes' and wait.",
        )
        self.assertEqual(
            extract_cleaned_text("'Visit 'Paris' and wait.'"),
            "Visit 'Paris' and wait.",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'books' now, please.'"),
            "Say 'books' now, please.",
        )
        self.assertEqual(
            extract_cleaned_text("'hello' and the dogs'.'"),
            "'hello' and the dogs'.'",
        )
        self.assertEqual(
            extract_cleaned_text("'Yes' works for me.'"),
            "'Yes' works for me.'",
        )
        self.assertEqual(extract_cleaned_text("'Yes' indeed.'"), "'Yes' indeed.'")
        self.assertEqual(
            extract_cleaned_text("'Paris' looks nice.'"),
            "'Paris' looks nice.'",
        )
        self.assertEqual(
            extract_cleaned_text("'Class' starts at noon.'"),
            "'Class' starts at noon.'",
        )
        self.assertEqual(
            extract_cleaned_text("'James' in-laws are here.'"),
            "James' in-laws are here.",
        )
        self.assertEqual(
            extract_cleaned_text("'Chris' to-do list is long.'"),
            "Chris' to-do list is long.",
        )
        self.assertEqual(
            extract_cleaned_text("'James' will is clear.'"),
            "James' will is clear.",
        )
        self.assertEqual(
            extract_cleaned_text("'James' and Mary's house is here.'"),
            "James' and Mary's house is here.",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'James' in-laws are here.'"),
            "Say 'James' in-laws are here.'",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'Yes' works for me.'"),
            "Say 'Yes' works for me.",
        )
        self.assertEqual(
            extract_cleaned_text("'Yes' will be fine.'"),
            "'Yes' will be fine.'",
        )
        self.assertEqual(
            extract_cleaned_text("'Yes' can be done.'"),
            "'Yes' can be done.'",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'Yes' will be fine.'"),
            "Say 'Yes' will be fine.",
        )
        self.assertEqual(
            extract_cleaned_text("'James' left shoe is here.'"),
            "James' left shoe is here.",
        )
        self.assertEqual(
            extract_cleaned_text("'James' help is needed.'"),
            "James' help is needed.",
        )
        self.assertEqual(
            extract_cleaned_text("'Yes' and Mary's book is here.'"),
            "'Yes' and Mary's book is here.'",
        )
        self.assertEqual(
            extract_cleaned_text("'Yes' in-person today.'"),
            "'Yes' in-person today.'",
        )
        self.assertEqual(
            extract_cleaned_text("'Say 'Yes' in-person today.'"),
            "Say 'Yes' in-person today.",
        )
        self.assertEqual(extract_cleaned_text("  "), "")

    def test_write_mode_rejects_rambling_expansions(self):
        original = "hello"
        ramble = "hello " + ("more " * 200)
        self.assertFalse(is_plausible_cleanup(original, ramble, mode="write"))
        self.assertTrue(is_plausible_cleanup(original, "Hello.", mode="write"))
        self.assertTrue(
            is_plausible_cleanup(
                "short", "much longer rewritten letter", mode="command"
            )
        )
        self.assertFalse(
            is_plausible_cleanup(
                "this is a fairly long dictated sentence",
                "Hi",
                mode="write",
            )
        )


class LocalTextCleanerTests(unittest.TestCase):
    def _paths(self, root: Path) -> AppPaths:
        return AppPaths(root / "support", root / "cache", root / "logs", root / "tmp")

    def _write_model(self, service: LocalTextCleaner) -> None:
        service.model_dir.mkdir(parents=True)
        (service.model_dir / "config.json").write_text("{}")
        (service.model_dir / "tokenizer.json").write_text("{}")
        (service.model_dir / "model.safetensors").write_bytes(b"weights")

    def test_prepare_requires_download_when_files_are_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            service = LocalTextCleaner(self._paths(Path(temp)))
            with self.assertRaises(WritingModelUnavailable):
                service.prepare(allow_download=False)

    def test_clean_uses_injected_generate(self):
        with tempfile.TemporaryDirectory() as temp:
            loads = []

            def load_fn(path):
                loads.append(path)
                return ("model", "tokenizer")

            service = LocalTextCleaner(
                self._paths(Path(temp)),
                load_fn=load_fn,
                generate_fn=lambda *_args: "  cleaned draft  ",
            )
            self._write_model(service)
            service.prepare(allow_download=False)
            self.assertTrue(service.is_ready)
            self.assertEqual(len(loads), 1)
            self.assertEqual(
                service.clean("um draft", mode="write", tone="Formal"),
                "cleaned draft",
            )

    def test_clean_rejects_empty_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            service = LocalTextCleaner(
                self._paths(Path(temp)),
                load_fn=lambda _path: ("model", "tokenizer"),
                generate_fn=lambda *_args: "   ",
            )
            self._write_model(service)
            service.prepare(allow_download=False)
            with self.assertRaises(WritingModelError):
                service.clean("hello", mode="write")

    def test_clean_rejects_truncated_generation_at_token_cap(self):
        class Result:
            text = "partial cleaned"
            truncated = True

        with tempfile.TemporaryDirectory() as temp:
            service = LocalTextCleaner(
                self._paths(Path(temp)),
                load_fn=lambda _path: ("model", "tokenizer"),
                generate_fn=lambda *_args: Result(),
            )
            self._write_model(service)
            service.prepare(allow_download=False)
            with self.assertRaises(WritingModelError):
                service.clean("hello there everyone", mode="write")

    def test_generation_hit_token_cap_uses_tokenizer_length(self):
        class Tokenizer:
            def encode(self, text):
                return text.split()

        self.assertTrue(
            generation_hit_token_cap("one two three", Tokenizer(), max_tokens=3)
        )
        self.assertFalse(generation_hit_token_cap("one two", Tokenizer(), max_tokens=3))

    def test_download_uses_pinned_revision_and_times_out(self):
        downloads = []

        def hang_download(repo_id, destination, on_status, revision=None):
            downloads.append((repo_id, revision))
            while True:
                time.sleep(0.05)

        with tempfile.TemporaryDirectory() as temp:
            service = LocalTextCleaner(
                self._paths(Path(temp)),
                download_fn=hang_download,
            )
            started = time.monotonic()
            with self.assertRaises(WritingModelUnavailable):
                service.prepare(allow_download=True, timeout_seconds=0.15)
            self.assertLess(time.monotonic() - started, 1.0)
            self.assertEqual(downloads[0][1], DEFAULT_WRITING_MODEL_REVISION)

    def test_thread_local_stream_replaces_import_time_stream(self):
        class FakeStream:
            pass

        class FakeCore:
            def default_device(self):
                return "cpu"

            def new_thread_local_stream(self, device):
                self.device = device
                return FakeStream()

        class FakeGenerate:
            generation_stream = object()

        core = FakeCore()
        module = FakeGenerate()
        self.assertTrue(use_thread_local_stream(module, core))
        self.assertIsInstance(module.generation_stream, FakeStream)
        self.assertEqual(core.device, "cpu")

    def test_thread_local_stream_is_skipped_when_mlx_cannot_make_one(self):
        class FakeCore:
            pass

        class FakeGenerate:
            generation_stream = "original"

        module = FakeGenerate()
        self.assertFalse(use_thread_local_stream(module, FakeCore()))
        self.assertEqual(module.generation_stream, "original")

    def test_worker_thread_can_use_the_writing_model_stream(self):
        try:
            import mlx.core as mx

            generate = importlib.import_module("mlx_lm.generate")
        except ImportError:
            self.skipTest("mlx and mlx-lm are not installed")
        errors = []

        def run() -> None:
            try:
                with mx.stream(generate.generation_stream):
                    mx.eval(mx.ones((2,)) + 1)
            except Exception as exc:
                errors.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        worker.join()
        self.assertEqual(errors, [])

    def test_zero_byte_weight_file_is_not_considered_present(self):
        with tempfile.TemporaryDirectory() as temp:
            service = LocalTextCleaner(self._paths(Path(temp)))
            service.model_dir.mkdir(parents=True)
            (service.model_dir / "config.json").write_text("{}")
            (service.model_dir / "tokenizer.json").write_text("{}")
            (service.model_dir / "model.safetensors").write_bytes(b"")
            self.assertFalse(service.model_present)


if __name__ == "__main__":
    unittest.main()
