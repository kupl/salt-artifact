"""
TypeGen + vLLM integration via LiteLLM.

Given a target in a Python file, this module extracts context with TypeGen's
static slicer, builds a TypeGen prompt, and queries a vLLM OpenAI-compatible
endpoint.
"""

import argparse
import ast
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import litellm

try:
    from cerebras.cloud.sdk import Cerebras
except Exception:
    Cerebras = None

try:
    from ast_operation import StaticSlicer
except Exception:
    StaticSlicer = None


def construct_regular_prompt(
    item: Dict[str, Any],
    ori_code: str,
    omit_type: bool = False,
    usertypes: Optional[List[str]] = None,
) -> str:
    maps = {
        "arg": "the argument",
        "return": "the return value of",
        "local": "variable",
        "function": "the function",
    }
    subject = maps.get(item["scope"], "symbol")

    if not omit_type:
        if usertypes is not None:
            return (
                "Python code: \n {}\nAvailable user-defined types:\n {}\n"
                "Q: What is the type of {} {}?\n"
                "A: The type of {} {} is `{}`.\n"
            ).format(
                ori_code,
                ", ".join(usertypes),
                subject,
                item["name"],
                subject,
                item["name"],
                item["processed_gttype"],
            )
        return (
            "Python code: \n {}\nQ: What is the type of {} {}?\n"
            "A: The type of {} {} is `{}`.\n"
        ).format(
            ori_code,
            subject,
            item["name"],
            subject,
            item["name"],
            item["processed_gttype"],
        )

    if usertypes is not None:
        prompt = (
            "Python code: \n {}\nAvailable user-defined types:\n {}\n"
            "Q: What is the type of {} {}?\n"
            "A: The type of {} {} is "
        ).format(
            ori_code,
            ", ".join(usertypes),
            subject,
            item["name"],
            subject,
            item["name"],
        )
    else:
        prompt = (
        "Python code: \n {}\nQ: What is the type of {} {}?\n"
        "A: The type of {} {} is "
        ).format(
            ori_code,
            subject,
            item["name"],
            subject,
            item["name"],
        )

    if item.get("scope") == "function":
        prompt += "Answer only in `(T1, T2, ...) -> TRet` format."
    return prompt


def construct_cot_prompt(
    item: Dict[str, Any],
    ori_code: str,
    omit_type: bool = False,
    usertypes: Optional[List[str]] = None,
    mode: str = "Self",
) -> str:
    maps = {
        "arg": "the argument",
        "return": "the return value of",
        "local": "variable",
        "function": "the function",
    }
    subject = maps.get(item["scope"], "symbol")

    if item.get("scope") == "function":
        question = (
            f"Q: What is the call signature type of the function {item['name']}? "
            "Answer only in `(T1, T2, ...) -> TRet` format.\n"
        )
    else:
        question = "Q: What is the type of {} {}?\n".format(subject, item["name"])

    if usertypes is not None:
        prompt_str = (
            "Python code: \n {}\nAvailable user-defined types:\n {}\n{}"
        ).format(ori_code, ", ".join(usertypes), question)
    else:
        prompt_str = "Python code: \n {}\n{}".format(ori_code, question)

    if not omit_type:
        if mode == "Self":
            prompt_str += "A: Let's think step by step.\n"
        else:
            prompt_str += "A: {}\n".format(item.get("cot", "Let's think step by step."))
    else:
        prompt_str += "A: "
    return prompt_str


def _normalize_model_name(model: str) -> str:
    """Return a LiteLLM model name compatible with OpenAI-style providers."""
    model = model.strip()
    if model.startswith("openai/"):
        return model
    return f"openai/{model}"


def _normalize_cerebras_model_name(model: str) -> str:
    """Return the model name expected by the Cerebras SDK."""
    model = model.strip()
    if model.startswith("cerebras/"):
        return model.split("/", 1)[1]
    if model.startswith("openai/"):
        return model.rsplit("/", 1)[-1]
    return model


class TypeGenVLLMInference:
    def __init__(
        self,
        vllm_base_url: str = "http://localhost:8000",
        api_key: str = "anything",
        provider: str = "openai-compatible",
    ):
        self.vllm_base_url = vllm_base_url.rstrip("/")
        self.api_key = api_key
        self.provider = provider
        self.slicer = StaticSlicer() if StaticSlicer is not None else None
        if self.slicer is None:
            raise RuntimeError("TypeGen static slicing requires hityper. Install other_tools/TypeGen/requirements.txt.")

        litellm.set_verbose = False

    def collect_usertypes(
        self,
        filename: str,
        project_root: Optional[str] = None,
    ) -> List[str]:
        """Collect user-defined class names from the file or entire project."""
        _EXCLUDE_DIRS = {"venv", ".venv", "__pycache__", "build", "dist", ".git", "site-packages"}

        if project_root is not None:
            py_files = [
                p for p in Path(project_root).rglob("*.py")
                if p.is_file() and not any(part in _EXCLUDE_DIRS for part in p.parts)
            ]
        else:
            py_files = [Path(filename)]

        class_names: set = set()
        for py_file in py_files:
            try:
                source = py_file.read_text(encoding="utf-8", errors="ignore")
                for node in ast.walk(ast.parse(source)):
                    if isinstance(node, ast.ClassDef):
                        class_names.add(node.name)
            except Exception:
                continue

        return sorted(class_names)

    def _extract_function_context(self, source: str, var_name: str, loc: str) -> Optional[str]:
        """Extract a function/method body by loc(func@class) for scope=function."""
        try:
            func_name, class_name = loc.split("@", 1)
        except ValueError:
            func_name, class_name = var_name, "global"

        try:
            root = ast.parse(source)
        except Exception:
            return None

        def _is_func(node: ast.AST) -> bool:
            return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))

        if class_name == "global":
            for node in root.body:
                if _is_func(node) and getattr(node, "name", None) == func_name:
                    return ast.unparse(node)
        else:
            for node in root.body:
                if isinstance(node, ast.ClassDef) and node.name == class_name:
                    for child in node.body:
                        if _is_func(child) and getattr(child, "name", None) == func_name:
                            return ast.unparse(child)

        for node in ast.walk(root):
            if _is_func(node) and getattr(node, "name", None) == var_name:
                return ast.unparse(node)
        return None

    def extract_context(
        self,
        filename: str,
        var_name: str,
        scope: str,
        loc: str,
        forward_hop: int = 3,
    ) -> str:
        """Extract context code by static slicing. Fallback to full file on error."""
        source = Path(filename).read_text(encoding="utf-8", errors="ignore")

        # if scope == "function":
        #     extracted = self._extract_function_context(source, var_name, loc)
        #     if extracted:
        #         return extracted
        #     return source

        if self.slicer is None:
            print("Static slicer is unavailable (missing hityper). Fallback to full file.")
            return source

        try:
            return self.slicer.run(
                filename=filename,
                name=var_name,
                scope=scope,
                loc=loc,
                forward_hop=forward_hop,
            )
        except Exception as e:
            print(f"Context extraction failed, fallback to full file: {e}")
            return source

    def build_prompt(
        self,
        context_code: str,
        var_name: str,
        scope: str,
        gt_type: str,
        use_cot: bool = False,
        usertypes: Optional[List[str]] = None,
        omit_type: bool = False,
        cot_text: Optional[str] = None,
    ) -> str:
        """Build a TypeGen prompt (regular or CoT)."""
        maps = {
            "arg": "the argument",
            "return": "the return value of",
            "local": "variable",
            "function": "the function",
        }
        subject = maps.get(scope, "symbol")
        if cot_text is None:
            cot_text = "Let's analyze the code step by step."
            if gt_type and not omit_type:
                cot_text += f" Therefore, the type of {subject} {var_name} is `{gt_type}`."
        item = {
            "name": var_name,
            "scope": scope,
            "processed_gttype": gt_type,
            "cot": cot_text,
        }

        if use_cot:
            return construct_cot_prompt(
                item,
                context_code,
                omit_type=omit_type,
                usertypes=usertypes,
                mode="Auto" if not omit_type else "Self",
            )
        return construct_regular_prompt(
            item,
            context_code,
            omit_type=omit_type,
            usertypes=usertypes,
        )

    def query_vllm(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 128,
        top_p: float = 1.0,
        n_completions: int = 1,
    ) -> Tuple[List[str], Dict[str, int]]:
        """Query vLLM through LiteLLM and return completion texts + token usage."""
        normalized_model = _normalize_model_name(model)

        usage_dict: Dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "reasoning_tokens": 0,
        }

        try:
            if self.provider == "cerebras":
                if Cerebras is None:
                    raise RuntimeError("cerebras-cloud-sdk is not installed")
                cerebras_key = self.api_key or os.environ.get("CEREBRAS_API_KEY")
                if not cerebras_key or cerebras_key == "anything":
                    cerebras_key = os.environ.get("CEREBRAS_API_KEY")
                if not cerebras_key:
                    raise RuntimeError("CEREBRAS_API_KEY is required for --provider cerebras")
                client = Cerebras(api_key=cerebras_key)
                response = client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=_normalize_cerebras_model_name(model),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                )
            else:
                response = litellm.completion(
                    model=normalized_model,
                    api_base=f"{self.vllm_base_url}/v1",
                    api_key=self.api_key,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    n=n_completions,
                )

            completions: List[str] = []
            for choice in getattr(response, "choices", []) or []:
                content = ""
                if hasattr(choice, "message") and choice.message is not None:
                    content = getattr(choice.message, "content", "") or ""
                elif isinstance(choice, dict):
                    message = choice.get("message", {})
                    if isinstance(message, dict):
                        content = message.get("content", "") or ""
                    else:
                        content = choice.get("text", "") or ""
                completions.append(content)

            usage = getattr(response, "usage", None)
            if usage is None and isinstance(response, dict):
                usage = response.get("usage")
            if usage is not None:
                if isinstance(usage, dict):
                    usage_dict["input_tokens"] = int(usage.get("prompt_tokens", 0) or 0)
                    usage_dict["output_tokens"] = int(usage.get("completion_tokens", 0) or 0)
                    usage_dict["total_tokens"] = int(usage.get("total_tokens", 0) or 0)

                    details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
                    if isinstance(details, dict):
                        usage_dict["reasoning_tokens"] = int(details.get("reasoning_tokens", 0) or 0)
                    elif "reasoning_tokens" in usage:
                        usage_dict["reasoning_tokens"] = int(usage.get("reasoning_tokens", 0) or 0)
                else:
                    usage_dict["input_tokens"] = int(getattr(usage, "prompt_tokens", 0) or 0)
                    usage_dict["output_tokens"] = int(getattr(usage, "completion_tokens", 0) or 0)
                    usage_dict["total_tokens"] = int(getattr(usage, "total_tokens", 0) or 0)

                    details = getattr(usage, "completion_tokens_details", None) or getattr(usage, "output_tokens_details", None)
                    if details is not None:
                        if isinstance(details, dict):
                            usage_dict["reasoning_tokens"] = int(details.get("reasoning_tokens", 0) or 0)
                        else:
                            usage_dict["reasoning_tokens"] = int(getattr(details, "reasoning_tokens", 0) or 0)
                    else:
                        usage_dict["reasoning_tokens"] = int(getattr(usage, "reasoning_tokens", 0) or 0)

                if usage_dict["total_tokens"] == 0:
                    usage_dict["total_tokens"] = usage_dict["input_tokens"] + usage_dict["output_tokens"]

            return completions, usage_dict
        except Exception as e:
            print("LLM query failed")
            print(f"  provider: {self.provider}")
            if self.provider == "cerebras":
                print(f"  model: {_normalize_cerebras_model_name(model)}")
            else:
                print(f"  base_url: {self.vllm_base_url}")
                print(f"  model: {normalized_model}")
            print(f"  reason: {e}")
            return [], usage_dict

    def infer(
        self,
        filename: str,
        var_name: str,
        scope: str,
        loc: str,
        gt_type: str = "",
        use_cot: bool = False,
        usertypes: Optional[List[str]] = None,
        auto_usertypes: bool = False,
        project_root: Optional[str] = None,
        forward_hop: int = 3,
        model: str = "openai/openai/gpt-oss-120b",
        temperature: float = 0.0,
        n_completions: int = 1,
        max_tokens: int = 128,
        demo_prefix: str = "",
    ) -> Dict[str, Any]:
        if usertypes is None and auto_usertypes:
            usertypes = self.collect_usertypes(filename, project_root) or None

        context = self.extract_context(filename, var_name, scope, loc, forward_hop)
        prompt = self.build_prompt(
            context,
            var_name,
            scope,
            gt_type,
            use_cot=use_cot,
            usertypes=usertypes,
            omit_type=True,
        )
        if demo_prefix:
            prompt = demo_prefix.rstrip() + "\n" + prompt

        completions, usage = self.query_vllm(
            prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            n_completions=n_completions,
        )

        return {
            "file": filename,
            "var_name": var_name,
            "scope": scope,
            "loc": loc,
            "gt_type": gt_type,
            "context": context,
            "prompt": prompt,
            "completions": completions,
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
            "reasoning_tokens": usage.get("reasoning_tokens", 0),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="TypeGen + vLLM inference")
    parser.add_argument("--file", required=True, help="Target file path")
    parser.add_argument("--var-name", required=True, help="Target variable/function name")
    parser.add_argument(
        "--scope",
        required=True,
        choices=["arg", "return", "local", "function"],
        help="Target scope",
    )
    parser.add_argument("--loc", required=True, help="Location format: func@class")
    parser.add_argument("--gt-type", default="", help="Optional ground truth type")
    parser.add_argument("--cot", action="store_true", help="Enable CoT prompt")
    parser.add_argument("--usertypes", nargs="+", default=None, help="User-defined types (manual)")
    parser.add_argument("--auto-usertypes", action="store_true", help="Auto-collect user-defined types from file/project")
    parser.add_argument("--project-root", default=None, help="Project root to scan for user-defined types (used with --auto-usertypes)")
    parser.add_argument("--forward-hop", type=int, default=3, help="Slicing hop count")
    parser.add_argument(
        "--provider",
        choices=("openai-compatible", "cerebras"),
        default="openai-compatible",
        help="LLM provider backend",
    )
    parser.add_argument(
        "--vllm-url",
        default="http://163.152.162.184:9003",
        help="OpenAI-compatible vLLM base URL",
    )
    parser.add_argument(
        "--model",
        default="openai/openai/gpt-oss-120b",
        help="Model name. Use gpt-oss-120b with --provider cerebras.",
    )
    parser.add_argument("--api-key", default="anything", help="API key; for Cerebras defaults to CEREBRAS_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument("--max-tokens", type=int, default=128, help="Max generated tokens")
    parser.add_argument("--n-completions", type=int, default=1, help="Number of completions")
    parser.add_argument("--output", default="inference_result.json", help="Output json path")
    args = parser.parse_args()

    inference = TypeGenVLLMInference(
        vllm_base_url=args.vllm_url,
        api_key=args.api_key,
        provider=args.provider,
    )
    result = inference.infer(
        filename=args.file,
        var_name=args.var_name,
        scope=args.scope,
        loc=args.loc,
        gt_type=args.gt_type,
        use_cot=args.cot,
        usertypes=args.usertypes,
        auto_usertypes=args.auto_usertypes,
        project_root=args.project_root,
        forward_hop=args.forward_hop,
        model=args.model,
        temperature=args.temperature,
        n_completions=args.n_completions,
        max_tokens=args.max_tokens,
    )

    Path(args.output).write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved: {args.output}")
    print(f"Completions: {len(result['completions'])}")


if __name__ == "__main__":
    main()
