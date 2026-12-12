from __future__ import annotations

from tests.golden_test import GOLDEN_FILES, format_yaml, read_yaml, run_golden


def main() -> None:
    if not GOLDEN_FILES:
        raise RuntimeError("No cases in tests/golden/*.yml")
    updates = []
    for path in GOLDEN_FILES:
        case = read_yaml(path)
        result = run_golden(case)
        if result["out_output"] != case["expected_output"]:
            raise AssertionError(
                f"{path.name}: expected {case['expected_output']!r}, "
                f"actual {result['out_output']!r}"
            )
        formatted = format_yaml({**case, **result})
        if path.read_text(encoding="utf-8") != formatted:
            updates.append((path, formatted))
        print(
            f"OK {path.stem}: "
            f"{result['out_ticks']} ticks, "
            f"{result['out_instructions']} instructions"
        )
    for path, formatted in updates:
        path.write_text(formatted, encoding="utf-8")
    print(f"Updated {len(updates)} of {len(GOLDEN_FILES)} golden files")


if __name__ == "__main__":
    main()