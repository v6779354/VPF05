#!/usr/bin/env python3
"""Генератор Telegram-бота: analysis_chain -> code_chain -> review_chain.

Ключи в .env: OPENAI_API_KEY (или PROXYAPI_API_KEY), BOT_TOKEN.
Модель по умолчанию: openai/gpt-5.6-sol через ProxyAPI.

    pip install -r requirements.txt
    cp .env.example .env   # заполните ключи
    python script.py "Бот, который отправляет случайные веселые истории"
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from langchain_core.runnables import Runnable, RunnableLambda
from openai import OpenAI

BASE_URL = "https://api.proxyapi.ru/v1"
DEFAULT_MODEL = "openai/gpt-5.6-sol"

ANALYSIS_SYSTEM = """Ты системный аналитик Telegram-ботов.
По текстовому заданию выдели структуру будущего бота.
Ответь ТОЛЬКО валидным JSON без Markdown и без пояснений.
Ключи строго такие:
{
  "commands": ["список команд вида /start — что делает"],
  "handlers": ["список обработчиков: имя, триггер и что делает"],
  "response_format": "текст, как бот отвечает пользователю",
  "needs_database": false,
  "dependencies": ["aiogram"]
}
commands и handlers — непустые массивы строк.
needs_database — boolean: true только если боту нужно хранить данные между перезапусками.
dependencies — pip-пакеты. Всегда включай "aiogram". Сторонние пакеты добавляй только если без них функцию нельзя сделать средствами стандартной библиотеки.
Язык описаний — русский."""

CODE_SYSTEM = """Ты пишешь готовые Telegram-боты на Python.
Отвечай только кодом, без объяснений.
Верни один цельный модуль Python и ничего больше: без Markdown, без ``` и без текста до или после кода.

Жёсткие требования:
- aiogram 3.x: Bot, Dispatcher, Router, фильтры Command и CommandStart, типы Message.
- Каждый обработчик объявлен как async def.
- Токен только так: os.environ["BOT_TOKEN"]. Не запрашивай токен через input().
- В начале модуля загрузи переменные из файла .env без python-dotenv:
    from pathlib import Path
    def load_dotenv(path: Path = Path(".env")) -> None:
        if not path.is_file():
            return
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            cleaned = value.strip().strip('"').strip("'")
            os.environ.setdefault(key.strip(), cleaned)
    load_dotenv()
- Точка входа:
    async def main() -> None:
        bot = Bot(token=os.environ["BOT_TOKEN"])
        dp = Dispatcher()
        dp.include_router(router)
        await dp.start_polling(bot)
    if __name__ == "__main__":
        asyncio.run(main())
- Никаких заглушек: запрещены TODO, FIXME, NotImplementedError, ellipsis (...) вместо тела, функции из одного pass.
- Каждый обработчик реально выполняет описанное действие и отвечает пользователю через await message.answer(...).
- Код обязан запускаться командой python <файл>.py после установки зависимостей; BOT_TOKEN берётся из .env или окружения.
- Если база нужна — sqlite3 из стандартной библиотеки, файл bot.db рядом со скриптом, таблицы создаются при старте.
- Не используй внешние API, которым нужен отдельный ключ, если задание этого прямо не требует. Данные вроде шуток и историй держи в самом модуле.
- Тексты для пользователя — на языке задания.
- Не импортируй python-dotenv."""

REVIEW_SYSTEM = """Ты ревьюер Python-кода Telegram-бота на aiogram 3.x.
Проверь переданный модуль и верни исправленную версию, которая запускается.
Проверки:
- нет синтаксических ошибок;
- есть корректный запуск: async def main, Dispatcher, include_router, await dp.start_polling(bot), if __name__ == "__main__", asyncio.run(main());
- импорты существуют и используются: aiogram, asyncio, os;
- токен читается как os.environ["BOT_TOKEN"] после загрузки .env;
- обработчики — async def и не являются заглушками.

Формат ответа, без Markdown-ограждений:
### ISSUES
- список проблем по одной на строку, либо строка none
### CODE
<полный исправленный модуль Python, и больше ничего после него>
Если код уже корректен, напиши none в ISSUES и верни тот же модуль в CODE без косметических переписываний."""


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Подхватывает .env, не перезаписывая уже заданные переменные."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        cleaned = value.strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), cleaned)


def _message_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    content = getattr(value, "content", value)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text") or block.get("content") or ""))
            else:
                parts.append(str(getattr(block, "text", "") or ""))
        return "\n".join(part for part in parts if part)
    return str(content)


def _extract_json(text: str) -> dict[str, Any]:
    raw = _message_text(text).strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    if fenced:
        raw = fenced.group(1).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"Модель не вернула JSON:\n{raw[:800]}")
    return json.loads(raw[start : end + 1])


def extract_python(text: str) -> str:
    """Достаёт исходник из ответа модели: блок ```python``` либо текст после маркера."""
    raw = _message_text(text).strip()
    if "### CODE" in raw:
        raw = raw.split("### CODE", 1)[1].strip()
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    if fenced:
        raw = max(fenced, key=len).strip()
    if raw.lower().startswith("python\n"):
        raw = raw.split("\n", 1)[1]
    raw = re.sub(r"^```(?:python|py)?\s*", "", raw.strip(), flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw).strip()
    return raw + "\n"


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "да", "нужна", "нужно"}:
            return True
        if normalized in {"0", "false", "no", "нет", "не нужна", "не нужно", ""}:
            return False
    return bool(value)


def normalize_spec(raw: dict[str, Any]) -> dict[str, Any]:
    def pick(*keys: str, default: Any) -> Any:
        for key in keys:
            if key in raw and raw[key] is not None:
                return raw[key]
        return default

    commands = pick("commands", "команды", default=[])
    handlers = pick("handlers", "обработчики", default=[])
    response_format = pick("response_format", "формат_ответа", "format", default="текст")
    needs_database = pick("needs_database", "database", "нужна_база", default=False)
    dependencies = pick("dependencies", "зависимости", default=["aiogram"])

    def as_list(value: Any) -> list[str]:
        if isinstance(value, str):
            return [value] if value.strip() else []
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return []

    deps = as_list(dependencies)
    if "aiogram" not in deps:
        deps.insert(0, "aiogram")
    return {
        "commands": as_list(commands),
        "handlers": as_list(handlers),
        "response_format": str(response_format),
        "needs_database": _as_bool(needs_database),
        "dependencies": deps,
    }


def parse_review(text: str) -> tuple[list[str], str]:
    raw = _message_text(text).strip()
    if raw.startswith("{") and "### CODE" not in raw:
        data = _extract_json(raw)
        issues = data.get("issues") or []
        if isinstance(issues, str):
            issues = [] if issues.strip().lower() in {"", "none", "нет", "ok"} else [issues]
        code = str(data.get("code") or "")
        return [str(item) for item in issues], extract_python(code) if code.strip() else ""

    issues: list[str] = []
    code_part = raw
    if "### CODE" in raw:
        before, code_part = raw.split("### CODE", 1)
        issues_block = before.split("### ISSUES", 1)[-1]
        for line in issues_block.splitlines():
            item = line.strip().lstrip("-•").strip()
            if item and item.lower() not in {"none", "нет", "ok", "нет проблем"}:
                issues.append(item)
    return issues, extract_python(code_part)


def _is_docstring(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _body_without_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if body and _is_docstring(body[0]):
        return body[1:]
    return body


def local_check(code: str) -> tuple[bool, list[str]]:
    """Минимальная проверка: синтаксис, импорты, запуск, отсутствие заглушек."""
    issues: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"SyntaxError: {exc.msg} (строка {exc.lineno})"]

    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    if "aiogram" not in imported:
        issues.append("нет импорта aiogram")
    if "asyncio" not in imported:
        issues.append("нет импорта asyncio")
    if "os" not in imported:
        issues.append("нет импорта os")
    if 'os.environ["BOT_TOKEN"]' not in code and "os.environ['BOT_TOKEN']" not in code:
        issues.append('токен должен читаться как os.environ["BOT_TOKEN"]')
    if "start_polling" not in code and "run_polling" not in code:
        issues.append("нет запуска polling (start_polling)")
    if "Dispatcher" not in code or "include_router" not in code:
        issues.append("нет Dispatcher и include_router")
    if 'if __name__' not in code or "asyncio.run" not in code:
        issues.append("нет точки входа if __name__ == '__main__' / asyncio.run")

    async_defs = [node for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef)]
    if not async_defs:
        issues.append("нет async def обработчиков")

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = _body_without_docstring(node.body)
        if len(body) == 1 and isinstance(body[0], ast.Pass):
            issues.append(f"заглушка pass в функции {node.name}")
        if len(body) == 1 and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            if body[0].value.value is Ellipsis:
                issues.append(f"заглушка ... в функции {node.name}")
        for stmt in body:
            if (
                isinstance(stmt, ast.Raise)
                and isinstance(stmt.exc, ast.Call)
                and isinstance(stmt.exc.func, ast.Name)
                and stmt.exc.func.id == "NotImplementedError"
            ):
                issues.append(f"NotImplementedError в функции {node.name}")

    if re.search(r"\b(TODO|FIXME)\b", code):
        issues.append("в коде остались TODO/FIXME")
    return (not issues), issues


def build_client() -> tuple[OpenAI, str]:
    """OpenAI SDK, направленный на ProxyAPI."""
    _load_dotenv()
    api_key = ""
    for name in ("OPENAI_API_KEY", "PROXYAPI_API_KEY", "PROXY_API_KEY"):
        api_key = os.environ.get(name, "").strip()
        if api_key:
            break
    if not api_key:
        raise SystemExit(
            "Задайте OPENAI_API_KEY (или PROXYAPI_API_KEY) в .env и запустите скрипт снова."
        )
    base_url = (
        os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("PROXYAPI_BASE_URL")
        or BASE_URL
    )
    model = (
        os.environ.get("OPENAI_MODEL")
        or os.environ.get("PROXYAPI_MODEL")
        or DEFAULT_MODEL
    )
    client = OpenAI(api_key=api_key, base_url=base_url.rstrip("/"))
    return client, model


def chat(client: OpenAI, model: str, system: str, user: str) -> str:
    """Один запрос через openai.Chat Completions."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_completion_tokens=16000,
        reasoning_effort="medium",
    )
    message = response.choices[0].message
    return _message_text(message.content or "")


def build_pipeline(client: OpenAI, model: str) -> Runnable:
    """Три звена: analysis_chain | code_chain | review_chain."""

    def run_analysis(state: dict[str, Any]) -> dict[str, Any]:
        raw = chat(client, model, ANALYSIS_SYSTEM, f"Задание:\n{state['task']}")
        spec = normalize_spec(_extract_json(raw))
        if not spec["commands"] or not spec["handlers"]:
            raise SystemExit("analysis_chain не выделил команды или обработчики.")
        return {"task": state["task"], "spec": spec}

    def run_code(state: dict[str, Any]) -> dict[str, Any]:
        user = (
            f"Задание:\n{state['task']}\n\n"
            f"Структура бота (JSON):\n{json.dumps(state['spec'], ensure_ascii=False, indent=2)}\n\n"
            "Напиши полный файл бота. Только код."
        )
        raw = chat(client, model, CODE_SYSTEM, user)
        code = extract_python(raw)
        if "aiogram" not in code:
            raise SystemExit("code_chain вернул ответ без кода aiogram-бота.")
        return {**state, "code": code}

    def _call_review(
        code: str, spec: dict[str, Any], local_issues: list[str]
    ) -> tuple[list[str], str]:
        user = (
            f"Структура, которой должен соответствовать бот:\n"
            f"{json.dumps(spec, ensure_ascii=False, indent=2)}\n\n"
            "Замечания статической проверки (исправь их, если список не пуст):\n"
            f"{chr(10).join(f'- {item}' for item in local_issues) or 'none'}\n\n"
            f"Код:\n{code}"
        )
        raw = chat(client, model, REVIEW_SYSTEM, user)
        return parse_review(raw)

    def run_review(state: dict[str, Any]) -> dict[str, Any]:
        original = state["code"]
        spec = state["spec"]
        issues, revised = _call_review(original, spec, [])
        candidate = revised if revised.strip() else original

        def accept(source: str) -> str | None:
            ok, _problems = local_check(source)
            return source if ok else None

        final = accept(candidate)
        review_issues = list(issues)
        if final is None:
            _ok, problems = local_check(candidate)
            if not issues and accept(original):
                final = original
            else:
                issues_retry, revised_retry = _call_review(
                    candidate, spec, problems or ["код не проходит local_check"]
                )
                review_issues.extend(issues_retry)
                retried = revised_retry if revised_retry.strip() else candidate
                final = accept(retried) or accept(original)
                if final is None:
                    _ok2, problems2 = local_check(retried)
                    details = "\n".join(f"- {item}" for item in problems2)
                    raise SystemExit(
                        f"review_chain: код не прошёл проверку:\n{details}\n\n{retried}"
                    )
        return {**state, "code": final, "review_issues": review_issues}

    analysis_chain = RunnableLambda(run_analysis).with_config(run_name="analysis_chain")
    code_chain = RunnableLambda(run_code).with_config(run_name="code_chain")
    review_chain = RunnableLambda(run_review).with_config(run_name="review_chain")
    return analysis_chain | code_chain | review_chain


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        raise SystemExit(
            'Использование: python script.py "Бот, который отправляет случайные веселые истории"'
        )
    task = sys.argv[1].strip()
    if not task:
        raise SystemExit("Пустое описание бота.")
    output = Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 else Path("bot.py")

    client, model = build_client()
    result = build_pipeline(client, model).invoke({"task": task})
    code = result["code"]
    if not code.endswith("\n"):
        code += "\n"
    output.write_text(code, encoding="utf-8")

    spec = result["spec"]
    print(f"Модель: {model}")
    print(f"Команды: {', '.join(spec['commands'])}")
    print(f"База данных: {'да' if spec['needs_database'] else 'нет'}")
    print("Зависимости бота: " + " ".join(spec["dependencies"]))
    issues = result.get("review_issues") or []
    if issues:
        print("review_chain исправил:")
        for item in issues:
            print(f"- {item}")
    else:
        print("review_chain: замечаний нет")
    print(f"Файл: {output.resolve()}")


if __name__ == "__main__":
    main()
