"""Optional on-device writing model for cleaned-up dictation.

The speech model still produces the raw transcript. This step is off unless
the user chooses Write or Command, and it never sends text off the Mac.
"""

from __future__ import annotations

import importlib
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .contracts import StatusCallback
from .storage import AppPaths

try:
    from huggingface_hub import snapshot_download as hf_snapshot_download
except ImportError:  # pragma: no cover - present after the runtime install
    hf_snapshot_download = None

try:
    from mlx_lm import generate as mlx_generate
    from mlx_lm import load as mlx_load
except ImportError:  # pragma: no cover - present after the runtime install
    mlx_generate = None
    mlx_load = None

try:
    from mlx_lm.sample_utils import make_sampler as mlx_make_sampler
except ImportError:  # pragma: no cover - older mlx-lm builds omit this helper
    mlx_make_sampler = None

try:
    import mlx.core as mlx_core
except ImportError:  # pragma: no cover - present after the runtime install
    mlx_core = None

# Apache-2.0 Qwen instruct model, 4-bit MLX build, about 1 GB on disk.
DEFAULT_WRITING_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
DEFAULT_WRITING_MODEL_DIR = "Qwen2.5-1.5B-Instruct-4bit"
DEFAULT_WRITING_MODEL_REVISION = "8b403126fc14f14cfc99bb4cfa72ecbc129ea677"
MAX_NEW_TOKENS = 1024
DEFAULT_DOWNLOAD_TIMEOUT_SECONDS = 600.0
# Leading apostrophes that shorten a word, such as 'til or 'cause.
_LEADING_ELISIONS = frozenset(
    {
        "bout",
        "cause",
        "cept",
        "cos",
        "cuz",
        "em",
        "fore",
        "fraid",
        "gainst",
        "n",
        "neath",
        "round",
        "til",
        "till",
        "tis",
        "twas",
        "tween",
        "twere",
        "twill",
    }
)
# A nested quote can close after sentence punctuation, as in 'hello.'
_QUOTE_CLOSE_PUNCTUATION = frozenset(".!?,;:")
# Words that usually sit outside a quotation, as in 'was' please or 'Yes' is fine.
_QUOTE_BOUNDARY_WORDS = frozenset(
    {
        "a",
        "again",
        "am",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "here",
        "i",
        "if",
        "in",
        "instead",
        "is",
        "it",
        "later",
        "may",
        "mean",
        "means",
        "might",
        "must",
        "nor",
        "not",
        "now",
        "of",
        "on",
        "once",
        "or",
        "please",
        "said",
        "say",
        "says",
        "shall",
        "she",
        "should",
        "so",
        "than",
        "that",
        "the",
        "then",
        "there",
        "they",
        "this",
        "to",
        "today",
        "tomorrow",
        "tonight",
        "too",
        "was",
        "we",
        "were",
        "when",
        "while",
        "will",
        "with",
        "would",
        "yesterday",
        "yet",
        "you",
    }
)
# Verbs and adverbs that usually sit outside a quotation, as in 'Yes' works.
_QUOTE_FOLLOWING_WORDS = frozenset(
    {
        "actually",
        "already",
        "also",
        "always",
        "appears",
        "asked",
        "asks",
        "became",
        "become",
        "becomes",
        "began",
        "begins",
        "brought",
        "called",
        "calls",
        "came",
        "comes",
        "certainly",
        "definitely",
        "exactly",
        "feels",
        "felt",
        "finds",
        "found",
        "gets",
        "goes",
        "got",
        "help",
        "helps",
        "indeed",
        "just",
        "keeps",
        "kept",
        "knows",
        "left",
        "likes",
        "looks",
        "made",
        "makes",
        "maybe",
        "needs",
        "never",
        "often",
        "perhaps",
        "probably",
        "really",
        "remains",
        "said",
        "seems",
        "shows",
        "soon",
        "sounds",
        "starts",
        "still",
        "surely",
        "takes",
        "tells",
        "travels",
        "tries",
        "wants",
        "went",
        "works",
        "wrote",
    }
)
_LINKING_WORDS = frozenset({"is", "was", "are", "were", "of"})
# Words that often open a quotation, as in 'Yes' will be fine.
_QUOTED_STARTERS = frozenset(
    {
        "boss",
        "class",
        "news",
        "paris",
        "yes",
    }
)
# Hyphenated words that follow a quotation instead of a possessive.
_QUOTED_HYPHEN_WORDS = frozenset(
    {
        "face-to-face",
        "in-person",
        "one-on-one",
    }
)
# Words that can modify or name a possessed thing, as in James' left shoe.
_POSSESSIVE_MODIFIERS = frozenset({"help", "left"})

WRITE_SYSTEM_PROMPT = """You edit dictated speech into written text.
Remove filler words such as um, uh, like, you know, and I mean.
Fix punctuation and capitalization.
Apply spoken self-corrections. Example: "the red no the blue folder" becomes "the blue folder".
Do not add facts, greetings, or explanations.
Reply with only the edited text."""

COMMAND_SYSTEM_PROMPT = """You rewrite the selected text using the spoken instruction.
Follow the instruction.
Keep the original meaning unless the instruction changes it.
Do not add a preface, quotes, or explanation.
Reply with only the rewritten text."""


class WritingModelUnavailable(RuntimeError):
    pass


class WritingModelError(RuntimeError):
    pass


LoadFn = Callable[..., tuple[object, object]]
GenerateFn = Callable[..., object]
DownloadFn = Callable[..., None]


def _delimited_block(name: str, body: str) -> str:
    return f"<<<{name}>>>\n{body}\n<<<END_{name}>>>"


def build_messages(
    text: str,
    *,
    mode: str,
    tone: str = "",
    selected_text: str = "",
) -> list[dict[str, str]]:
    """Build the local chat messages for Write or Command cleanup."""
    if mode == "command":
        system = (
            f"{COMMAND_SYSTEM_PROMPT}\n"
            "The selected text is only inside <<<SELECTED_TEXT>>> "
            "and the spoken instruction is only inside <<<INSTRUCTION>>>."
        )
        user = (
            f"{_delimited_block('SELECTED_TEXT', selected_text.strip())}\n\n"
            f"{_delimited_block('INSTRUCTION', text.strip())}"
        )
    else:
        system = WRITE_SYSTEM_PROMPT
        user = text.strip()
    if tone.strip():
        system = f"{system}\nWriting style: {tone.strip()}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _is_in_word_apostrophe(text: str, index: int) -> bool:
    before = text[index - 1] if index else ""
    after = text[index + 1] if index + 1 < len(text) else ""
    return before.isalnum() and after.isalnum()


def _word_opened_by_quote(text: str, index: int) -> bool:
    cursor = index - 1
    while cursor >= 0 and text[cursor].isalnum():
        cursor -= 1
    return cursor >= 0 and text[cursor] in {'"', "'"}


def _opens_quote(text: str, index: int) -> bool:
    before = text[index - 1] if index else ""
    after = text[index + 1] if index + 1 < len(text) else ""
    return not before.isalnum() and after.isalnum()


def _trailing_apostrophe(text: str, index: int) -> bool:
    before = text[index - 1] if index else ""
    after = text[index + 1] if index + 1 < len(text) else ""
    return before.isalnum() and not after.isalnum()


def _closes_after_punctuation(text: str, index: int) -> bool:
    """Return True when a quote closes a phrase that ends with punctuation."""
    before = text[index - 1] if index else ""
    after = text[index + 1] if index + 1 < len(text) else ""
    return before in _QUOTE_CLOSE_PUNCTUATION and not after.isalnum()


def _quoted_token_end(text: str, index: int) -> int:
    end = index + 1
    while end < len(text) and text[end].isalnum():
        end += 1
    return end


def _is_decade_or_year(token: str) -> bool:
    """Return True for short year forms such as 90s, 90S, or 99."""
    if len(token) == 2 and token.isdigit():
        return True
    return len(token) == 3 and token[:2].isdigit() and token[2] in {"s", "S"}


def _is_apostrophe(text: str, index: int, *, wrapper: bool) -> bool:
    """Return True when a single quote is an apostrophe, not a quotation mark."""
    if text[index] != "'":
        return False
    # The outer wrapper can sit in front of a number or an elision such as 'til.
    if wrapper and index == 0:
        return False
    if _is_in_word_apostrophe(text, index):
        return True
    before = text[index - 1] if index else ""
    after = text[index + 1] if index + 1 < len(text) else ""
    if before.isalnum() or not after.isalnum():
        return False
    end = _quoted_token_end(text, index)
    # 'hello' and '5' are quotations, even when the word is also an elision.
    if end < len(text) and text[end] == "'":
        return False
    token = text[index + 1 : end]
    if after.isdigit():
        # '90s and '99 are apostrophes. '5 apples' is a quotation.
        return _is_decade_or_year(token)
    # 'til and 'cause are apostrophes. 'hello.' is a quotation.
    return token.lower() in _LEADING_ELISIONS


def _token_after_apostrophe(text: str, index: int) -> str:
    """Return the next token after an apostrophe, keeping an internal hyphen."""
    rest = text[index + 1 :].lstrip()
    letters = []
    for offset, char in enumerate(rest):
        if char.isalnum():
            letters.append(char)
            continue
        if (
            char == "-"
            and letters
            and offset + 1 < len(rest)
            and rest[offset + 1].isalnum()
        ):
            letters.append(char)
            continue
        break
    return "".join(letters)


def _word_after_token(text: str, index: int, token: str) -> str:
    """Return the word that follows token after an apostrophe."""
    rest = text[index + 1 :].lstrip()
    if rest.lower().startswith(token.lower()):
        rest = rest[len(token) :]
    return _token_after_apostrophe(" " + rest, 0).lower()


def _word_before_apostrophe(text: str, index: int) -> str:
    """Return the word immediately before an apostrophe."""
    end = index
    start = index
    while start > 0 and text[start - 1].isalnum():
        start -= 1
    return text[start:end]


def _possessive_phrase_continues(text: str, index: int) -> bool:
    """Return True when the apostrophe belongs to a possessive phrase."""
    owner = _word_before_apostrophe(text, index).lower()
    # 'Yes' and 'Paris' open a quotation. James' can own the next word.
    if owner in _QUOTED_STARTERS:
        return False
    token = _token_after_apostrophe(text, index)
    if not token:
        return False
    next_word = token.lower()
    following = _word_after_token(text, index, token)
    # in-person follows a quotation. in-laws and to-do belong to a possessive.
    if "-" in next_word:
        return next_word not in _QUOTED_HYPHEN_WORDS
    # James' will is clear. James' can of soup. Not 'Yes' will be fine.
    if next_word in {"will", "can"} and following in _LINKING_WORDS:
        return True
    # James' and Mary's house keeps going. 'Yes' and no does not.
    if next_word == "and":
        rest = text[index + 1 :].lstrip()
        after_and = rest[3:].lstrip() if rest.lower().startswith("and") else ""
        partner = _token_after_apostrophe(" " + after_and, 0)
        partner_end = len(partner)
        return (
            bool(partner)
            and partner_end < len(after_and)
            and after_and[partner_end] == "'"
        )
    # James' left shoe and James' help is needed are possessives.
    if next_word in _POSSESSIVE_MODIFIERS:
        if next_word == "help":
            return following in _LINKING_WORDS
        return (
            bool(following)
            and following not in _QUOTE_BOUNDARY_WORDS
            and (following not in _QUOTE_FOLLOWING_WORDS)
        )
    if next_word in _QUOTE_BOUNDARY_WORDS or next_word in _QUOTE_FOLLOWING_WORDS:
        return False
    return True


def _possessive_wrapper_continues(text: str, index: int) -> bool:
    """Return True when 'James' book' keeps going to the final wrapper quote."""
    word_start = index - 1
    while word_start > 0 and text[word_start].isalnum():
        word_start -= 1
    word = text[word_start + 1 : index]
    # A quoted reply such as 'Yes' please' is not a possessive phrase.
    if not word[:1].isupper() or not word.lower().endswith("s") or text[-1] != "'":
        return False
    return _possessive_phrase_continues(text, index)


def _nested_single_quote_close(text: str, open_index: int) -> int | None:
    """Close a nested single quote after its word or ending punctuation."""
    last_close = None
    index = open_index + 1
    while index < len(text):
        if text[index] != "'" or _is_apostrophe(text, index, wrapper=False):
            index += 1
            continue
        if _trailing_apostrophe(text, index):
            last_close = index
            index += 1
            continue
        if _closes_after_punctuation(text, index):
            quoted = text[open_index + 1 : last_close] if last_close is not None else ""
            # 'hello.' closes here. 'James' book.' inside a longer reply does too.
            if last_close is None or index != len(text) - 1:
                return index
            # 'the dogs' bowls.' is still open. 'was' please.' and
            # 'the dogs' bowls' please.' already closed on a word.
            if " " in quoted and "'" not in quoted:
                return index
        break
    return last_close


def _closing_quote_index(text: str, open_index: int, quote: str) -> int | None:
    """Return the index that closes the quote opened at open_index."""
    if quote == "'" and open_index != 0:
        return _nested_single_quote_close(text, open_index)
    index = open_index + 1
    while index < len(text):
        if text[index] != quote or (
            quote == "'" and _is_apostrophe(text, index, wrapper=open_index == 0)
        ):
            index += 1
            continue
        if _opens_quote(text, index):
            nested = (
                _nested_single_quote_close(text, index)
                if quote == "'"
                else _closing_quote_index(text, index, quote)
            )
            if nested is None:
                index += 1
                continue
            index = nested + 1
            continue
        if quote == "'" and _trailing_apostrophe(text, index):
            if not _word_opened_by_quote(text, index):
                # dogs' is possessive. The last quote in 'Hello there' closes the wrapper.
                if not (open_index == 0 and index == len(text) - 1):
                    index += 1
                    continue
            # 'James' book' opens with a quote, so an early apostrophe may be
            # possessive. 'Yes' and 'hello' close as soon as that quoted word ends.
            if index != len(text) - 1 and _possessive_wrapper_continues(text, index):
                index += 1
                continue
        return index
    return None


def _unwrap_matching_quotes(text: str) -> str:
    """Remove wrapping quotes, but keep quotes that belong to the sentence."""
    if len(text) < 2 or text[0] != text[-1] or text[0] not in {'"', "'"}:
        return text
    if _closing_quote_index(text, 0, text[0]) != len(text) - 1:
        return text
    unwrapped = text[1:-1].strip()
    return _restore_possessive_closer(text, unwrapped)


def _restore_possessive_closer(original: str, unwrapped: str) -> str:
    """Put back a possessive closer dropped from a wrapped reply."""
    if (
        len(original) < 4
        or original[-1] != "'"
        or original[-2] not in _QUOTE_CLOSE_PUNCTUATION
        or not unwrapped
        or unwrapped[-1] not in _QUOTE_CLOSE_PUNCTUATION
    ):
        return unwrapped
    index = 0
    while index < len(unwrapped):
        if unwrapped[index] != "'" or not _opens_quote(unwrapped, index):
            index += 1
            continue
        end = _quoted_token_end(unwrapped, index)
        word = unwrapped[index + 1 : end]
        if (
            end < len(unwrapped)
            and unwrapped[end] == "'"
            and word.lower().endswith("s")
        ):
            rest = unwrapped[end + 1 :].strip()
            if rest and rest[-1] in _QUOTE_CLOSE_PUNCTUATION and "'" not in rest:
                # 'James' book lost its closer. 'Yes' works did not.
                if _possessive_phrase_continues(unwrapped, end):
                    return unwrapped + "'"
        index = max(end, index + 1)
    return unwrapped


def extract_cleaned_text(raw: str) -> str:
    """Strip common model wrappers without changing the words."""
    text = str(raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return _unwrap_matching_quotes(text)


def is_plausible_cleanup(original: str, cleaned: str, *, mode: str) -> bool:
    """Reject empty, tiny, or obviously rambling Write-mode expansions."""
    if not cleaned.strip():
        return False
    if mode == "command":
        return True
    if len(cleaned) > max(400, len(original) * 4):
        return False
    if len(original) >= 16 and len(cleaned) < max(8, len(original) // 5):
        return False
    return True


def normalize_generation(raw: object) -> tuple[str, bool]:
    """Accept either a string or an object with text/truncated attributes."""
    if isinstance(raw, str):
        return raw, False
    text = getattr(raw, "text", None)
    if text is None:
        text = str(raw)
    return str(text), bool(getattr(raw, "truncated", False))


def generation_hit_token_cap(
    text: str, tokenizer=None, *, max_tokens: int = MAX_NEW_TOKENS
) -> bool:
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        return False
    try:
        return len(encode(text)) >= max_tokens
    except Exception:
        return False


def _default_download(
    repo_id: str,
    destination: Path,
    on_status: StatusCallback | None,
    revision: str = DEFAULT_WRITING_MODEL_REVISION,
) -> None:
    if hf_snapshot_download is None:
        raise WritingModelUnavailable("huggingface_hub is not available")
    if on_status is not None:
        on_status("Downloading writing model")
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    hf_snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(destination),
    )


def use_thread_local_stream(generate_module, core) -> bool:
    """Let the writing model run on whichever thread asks for text.

    mlx-lm 0.30.7 creates one MLX stream when it is imported, and current MLX
    only lets the importing thread use it. The app imports on the main thread
    and generates on a worker, so every call would fail. Newer mlx-lm releases
    make this same replacement themselves.
    """
    make_stream = getattr(core, "new_thread_local_stream", None)
    if make_stream is None or not hasattr(generate_module, "generation_stream"):
        return False
    generate_module.generation_stream = make_stream(core.default_device())
    return True


if mlx_generate is not None and mlx_core is not None:
    # ``mlx_lm.generate`` names both a module and a function; import_module is
    # the unambiguous way to reach the module.
    use_thread_local_stream(importlib.import_module("mlx_lm.generate"), mlx_core)


def _default_load(model_dir: str) -> tuple[object, object]:
    if mlx_load is None:
        raise WritingModelUnavailable("mlx_lm is not available")
    return mlx_load(model_dir)


def _default_generate(model, tokenizer, prompt: str) -> str:
    if mlx_generate is None:
        raise WritingModelUnavailable("mlx_lm is not available")
    if mlx_make_sampler is not None:
        try:
            return mlx_generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=MAX_NEW_TOKENS,
                sampler=mlx_make_sampler(temp=0.1),
                verbose=False,
            )
        except TypeError:
            pass
    return mlx_generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=MAX_NEW_TOKENS,
        verbose=False,
    )


def render_prompt(tokenizer, messages: list[dict[str, str]]) -> str:
    apply = getattr(tokenizer, "apply_chat_template", None)
    if apply is None:
        return "\n\n".join(item["content"] for item in messages) + "\n"
    try:
        rendered = apply(messages, tokenize=False, add_generation_prompt=True)
    except TypeError:
        rendered = apply(messages, add_generation_prompt=True)
    if isinstance(rendered, str):
        return rendered
    decode = getattr(tokenizer, "decode", None)
    if decode is not None:
        return str(decode(rendered))
    return str(rendered)


class LocalTextCleaner:
    """Own the optional local writing model and serialize inference calls."""

    def __init__(
        self,
        paths: AppPaths,
        *,
        model_id: str = DEFAULT_WRITING_MODEL,
        model_dir_name: str = DEFAULT_WRITING_MODEL_DIR,
        model_revision: str = DEFAULT_WRITING_MODEL_REVISION,
        load_fn: LoadFn | None = None,
        generate_fn: GenerateFn | None = None,
        download_fn: DownloadFn | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._paths = paths
        self._model_id = model_id
        self._model_dir_name = model_dir_name
        self._model_revision = model_revision
        self._load_fn = load_fn
        self._generate_fn = generate_fn
        self._download_fn = download_fn
        self._logger = logger or logging.getLogger("freevoicetranscribe.cleanup")
        self._model = None
        self._tokenizer = None
        self._prepare_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    @property
    def model_dir(self) -> Path:
        return self._paths.writing_model_root / self._model_dir_name

    @property
    def model_present(self) -> bool:
        config = self.model_dir / "config.json"
        tokenizer = self.model_dir / "tokenizer.json"
        try:
            if config.stat().st_size <= 0 or tokenizer.stat().st_size <= 0:
                return False
        except OSError:
            return False
        for pattern in ("*.safetensors", "*.npz"):
            for candidate in self.model_dir.glob(pattern):
                try:
                    if candidate.is_file() and candidate.stat().st_size > 0:
                        return True
                except OSError:
                    continue
        return False

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def prepare(
        self,
        *,
        allow_download: bool,
        on_status: StatusCallback | None = None,
        cancel_event: threading.Event | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        if self.is_ready:
            return
        if not allow_download and not self.model_present:
            raise WritingModelUnavailable(
                "The local writing model has not been downloaded"
            )

        with self._prepare_lock:
            if self.is_ready:
                return
            if cancel_event is not None and cancel_event.is_set():
                raise WritingModelUnavailable("Writing model download was cancelled")
            try:
                if not self.model_present:
                    if not allow_download:
                        raise WritingModelUnavailable(
                            "The local writing model has not been downloaded"
                        )
                    self._download_model(
                        on_status=on_status,
                        cancel_event=cancel_event,
                        timeout_seconds=timeout_seconds,
                    )
                if cancel_event is not None and cancel_event.is_set():
                    raise WritingModelUnavailable(
                        "Writing model download was cancelled"
                    )
                if on_status is not None:
                    on_status("Loading writing model")
                loader = self._load_fn or _default_load
                model, tokenizer = loader(str(self.model_dir))
                self._model = model
                self._tokenizer = tokenizer
            except WritingModelUnavailable:
                raise
            except Exception as exc:
                self._logger.warning(
                    "Writing model preparation failed: %s", type(exc).__name__
                )
                raise WritingModelUnavailable(
                    "The writing model could not be prepared. Check the network and free disk space."
                ) from exc
            if on_status is not None:
                on_status("Writing model ready")

    def _download_model(
        self,
        *,
        on_status: StatusCallback | None,
        cancel_event: threading.Event | None,
        timeout_seconds: float | None,
    ) -> None:
        error: list[BaseException] = []
        finished = threading.Event()

        def run() -> None:
            try:
                downloader = self._download_fn or _default_download
                try:
                    downloader(
                        self._model_id,
                        self.model_dir,
                        on_status,
                        self._model_revision,
                    )
                except TypeError:
                    downloader(self._model_id, self.model_dir, on_status)
            except BaseException as exc:
                error.append(exc)
            finally:
                finished.set()

        thread = threading.Thread(target=run, name="fvt-writing-download", daemon=True)
        thread.start()
        deadline = (
            None
            if timeout_seconds is None
            else time.monotonic() + max(0.0, timeout_seconds)
        )
        while not finished.wait(0.05):
            if cancel_event is not None and cancel_event.is_set():
                raise WritingModelUnavailable("Writing model download was cancelled")
            if deadline is not None and time.monotonic() >= deadline:
                if cancel_event is not None:
                    cancel_event.set()
                raise WritingModelUnavailable("Writing model download timed out")
        if error:
            raise error[0]

    def clean(
        self,
        text: str,
        *,
        mode: str,
        tone: str = "",
        selected_text: str = "",
    ) -> str:
        original = str(text).strip()
        if not original:
            return original
        if self._model is None or self._tokenizer is None:
            raise WritingModelUnavailable("The writing model is not ready")
        messages = build_messages(
            original, mode=mode, tone=tone, selected_text=selected_text
        )
        try:
            with self._inference_lock:
                prompt = render_prompt(self._tokenizer, messages)
                generate = self._generate_fn or _default_generate
                raw, truncated = normalize_generation(
                    generate(self._model, self._tokenizer, prompt)
                )
            if truncated or generation_hit_token_cap(raw, self._tokenizer):
                raise WritingModelError("The writing model stopped at the token limit")
            cleaned = extract_cleaned_text(raw)
            if not is_plausible_cleanup(original, cleaned, mode=mode):
                raise WritingModelError("The writing model returned unusable text")
            return cleaned
        except (WritingModelUnavailable, WritingModelError):
            raise
        except Exception as exc:
            self._logger.warning("Local writing cleanup failed: %s", type(exc).__name__)
            raise WritingModelError("Local writing cleanup failed. Try again.") from exc
