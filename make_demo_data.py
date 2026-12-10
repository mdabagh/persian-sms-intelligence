"""Build a tiny training ZIP from hand-written fictional examples."""
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


EXAMPLES = {
    "train": {
        "promotion.discount": [
            "جشن تخفیف دفترهای رنگی آغاز شد",
            "با تخفیف ویژه یک مداد نو بخر",
            "تخفیف آخر هفته برای خرید پاک کن",
            "حراج دفتر نقاشی با تخفیف ویژه",
        ],
        "commerce.order.shipped": [
            "بسته دفتر شما ارسال شد",
            "سفارش مداد شما تحویل پست شد",
            "بسته پاک کن از انبار ارسال شد",
            "سفارش دفتر نقاشی شما در راه است",
        ],
    },
    "validation": {
        "promotion.discount": ["تخفیف خرید دفتر شطرنجی شروع شد"],
        "commerce.order.shipped": ["بسته دفتر شطرنجی تحویل پست شد"],
    },
    "test": {
        "promotion.discount": ["مداد رنگی امروز با تخفیف ویژه"],
        "commerce.order.shipped": ["سفارش مداد رنگی امروز ارسال شد"],
    },
}


def main():
    dataset = Path("demo-training.zip")
    if dataset.exists():
        raise SystemExit("demo-training.zip already exists. Use the existing ZIP or run in a new directory.")
    with ZipFile(dataset, "x", ZIP_DEFLATED) as archive:
        for split, classes in EXAMPLES.items():
            lines = []
            for label, messages in classes.items():
                for message in messages:
                    row = {"text": message, "messageType": label, "typeLossWeight": 1.0}
                    lines.append(json.dumps(row, ensure_ascii=False))
            archive.writestr(f"{split}.jsonl", "\n".join(lines) + "\n")
    print(dataset)


if __name__ == "__main__":
    main()
