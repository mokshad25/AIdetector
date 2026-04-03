# evaluation/evaluate.py
# Comprehensive evaluation of the AI text detector.
# Measures accuracy, precision, recall, F1, and identifies failure cases.
#
# Run from project root:
# PYTHONPATH=/Users/mokshad/Desktop/AIdetector/backend python evaluation/evaluate.py

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from core.bert_scorer import bert_scorer
from core.aggregator import aggregate_scores
from core.preprocessor import preprocess, split_sentences
from config.settings import settings

import json
from datetime import datetime

# ── Test Dataset ──
# Carefully curated test cases across different text types.
# Each has a known ground truth label.
TEST_CASES = [

    # ── CLEAR AI TEXTS ──
    {
        "id": "ai_001",
        "label": "AI",
        "category": "Wikipedia-style",
        "text": "The mitochondria is the powerhouse of the cell. It is worth noting that this organelle plays a crucial role in energy production. Furthermore, it is important to note that ATP synthesis occurs within its membrane. In the context of cellular biology, it serves as the primary energy source for most cellular activities.",
    },
    {
        "id": "ai_002",
        "label": "AI",
        "category": "Wikipedia-style",
        "text": "The French Revolution was a period of radical political and societal transformation in France that began with the Estates General of 1789. It is important to note that this period fundamentally altered the course of modern history. Furthermore, the revolution played a crucial role in establishing democratic ideals across Europe. The consequences of these events reflect the broader struggle for liberty and equality.",
    },
    {
        "id": "ai_003",
        "label": "AI",
        "category": "Academic-style",
        "text": "It is worth noting that climate change represents one of the most significant challenges facing humanity today. The evidence suggests that global temperatures have risen by approximately 1.1 degrees Celsius since pre-industrial times. Furthermore, it is important to understand that these changes have far-reaching implications for ecosystems worldwide. In conclusion, immediate action is required to address this pressing issue.",
    },
    {
        "id": "ai_004",
        "label": "AI",
        "category": "Explanatory",
        "text": "Machine learning is a subset of artificial intelligence that enables systems to learn from data. It is worth noting that this technology plays a crucial role in modern applications. Furthermore, neural networks serve as the foundation for deep learning models. Additionally, these systems can identify patterns that would be difficult for humans to detect manually.",
    },
    {
        "id": "ai_005",
        "label": "AI",
        "category": "Business",
        "text": "The company's strategic initiatives reflect a commitment to sustainable growth. It is important to note that these efforts are aligned with industry best practices. Furthermore, the organization has implemented several key performance indicators to measure progress. In the context of the current market environment, these measures serve as critical benchmarks for success.",
    },

    # ── CLEAR HUMAN TEXTS ──
    {
        "id": "human_001",
        "label": "Human",
        "category": "Creative/Personal",
        "text": "I never meant to stay this long. The town had a way of holding you, not with force but with small familiar things — the smell of rain on hot asphalt, the way the diner light flickered every Tuesday. I told myself I'd leave after summer. That was three years ago.",
    },
    {
        "id": "human_002",
        "label": "Human",
        "category": "Casual",
        "text": "just got back from the gym, absolutely destroyed. legs are done. gonna eat everything in my fridge and pass out. no regrets honestly. also if anyone knows a good foam roller brand lmk because mine is literally falling apart",
    },
    {
        "id": "human_003",
        "label": "Human",
        "category": "Journalism",
        "text": "The hearing lasted four hours. Nobody left happy. Three senators walked out before the final vote, and the two that stayed looked like they'd rather be anywhere else. Outside, protesters had been there since seven in the morning — a smaller crowd than expected, but louder.",
    },
    {
        "id": "human_004",
        "label": "Human",
        "category": "Personal narrative",
        "text": "My grandmother kept everything. Old letters, broken watches, a button tin that rattled when you shook it. After she died we spent three days going through her house and still didn't finish. My mother cried twice — once over a photo she didn't recognize, and once over one she did.",
    },
    {
        "id": "human_005",
        "label": "Human",
        "category": "Technical (human)",
        "text": "The bug was in the retry logic. I'd assumed the timeout was being set correctly but it wasn't — we were actually retrying immediately, which hammered the database. Once I added the exponential backoff it stopped. Took me two days to find a three-line fix.",
    },

    # ── HARD CASES (edge cases the model struggles with) ──
    {
        "id": "hard_001",
        "label": "Human",
        "category": "Formal human writing",
        "text": "The evidence presented by the prosecution was largely circumstantial. The defendant maintained his innocence throughout the proceedings, and his counsel argued persuasively that the timeline did not support the charge. The jury deliberated for six hours before returning a verdict.",
    },
    {
        "id": "hard_002",
        "label": "AI",
        "category": "Lightly edited AI",
        "text": "Shakespeare's influence on the English language cannot be overstated. He invented over 1,700 words we still use today. His plays explored the full range of human experience — love, betrayal, ambition, grief. Four hundred years later, people still quote him without knowing it.",
    },
    {
        "id": "hard_003",
        "label": "Human",
        "category": "Academic human",
        "text": "The results indicate a statistically significant correlation between sleep deprivation and decreased cognitive performance. Participants who slept fewer than six hours showed a 23% reduction in reaction time compared to the control group. These findings are consistent with prior research in this area.",
    },
    {
        "id": "hard_004",
        "label": "AI",
        "category": "Conversational AI",
        "text": "Honestly, I think the movie was pretty good. Sure, some parts dragged a bit in the middle, but the ending made up for it. The performances were solid across the board, and the cinematography was genuinely impressive in places.",
    },
    {
        "id": "hard_005",
        "label": "Human",
        "category": "Wikipedia-style human",
        "text": "The Battle of Thermopylae was fought in 480 BC between an alliance of Greek city-states and the Persian Empire. The Greeks held the narrow coastal pass for three days. The battle became legendary not for its outcome — the Greeks lost — but for the courage of the defenders.",
    },
]


def run_evaluation():
    """
    Full evaluation pipeline:
    1. Load model
    2. Score all test cases
    3. Compute metrics
    4. Identify failure cases
    5. Print report
    """

    print("=" * 60)
    print("AI TEXT DETECTOR — EVALUATION REPORT")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)

    # Load model
    print("\nLoading model...")
    bert_scorer.load()
    print("Model ready.\n")

    results = []
    threshold = settings.CONFIDENCE_THRESHOLD # 0.63 based on empirical tuning

    # Score each test case
    print("Scoring test cases...\n")
    for case in TEST_CASES:
        try:
            cleaned = preprocess(case["text"])
            bert_result = bert_scorer.score_text(cleaned)
            sentences = split_sentences(cleaned, min_length=settings.MIN_SENTENCE_LENGTH)
            sentences = sentences[:settings.MAX_SENTENCES]
            sentence_scores = bert_scorer.score_sentences(sentences)
            result = aggregate_scores(
                bert_result=bert_result,
                text=cleaned,
                sentence_scores=sentence_scores,
            )

            predicted_label = "AI" if result["ai_probability"] >= threshold else "Human"
            correct = predicted_label == case["label"]

            results.append({
                "id": case["id"],
                "category": case["category"],
                "true_label": case["label"],
                "predicted_label": predicted_label,
                "ai_probability": result["ai_probability"],
                "bert_score": result["scores"]["bert_score"],
                "stylo_score": result["scores"]["stylometric_score"],
                "correct": correct,
            })

            status = "✓" if correct else "✗"
            print(
                f"  {status} [{case['id']}] {case['category']:<25} "
                f"True: {case['label']:<6} "
                f"Pred: {predicted_label:<6} "
                f"Score: {result['ai_probability']:.2%}"
            )

        except Exception as e:
            print(f"  ERROR [{case['id']}]: {e}")

    # ── Compute metrics ──
    print("\n" + "=" * 60)
    print("METRICS")
    print("=" * 60)

    total       = len(results)
    correct     = sum(1 for r in results if r["correct"])
    accuracy    = correct / total if total > 0 else 0

    # True positives, false positives, etc.
    tp = sum(1 for r in results if r["true_label"] == "AI"    and r["predicted_label"] == "AI")
    tn = sum(1 for r in results if r["true_label"] == "Human" and r["predicted_label"] == "Human")
    fp = sum(1 for r in results if r["true_label"] == "Human" and r["predicted_label"] == "AI")
    fn = sum(1 for r in results if r["true_label"] == "AI"    and r["predicted_label"] == "Human")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"\n  Total test cases : {total}")
    print(f"  Correct          : {correct}")
    print(f"  Accuracy         : {accuracy:.2%}")
    print(f"\n  True Positives   : {tp}  (AI correctly identified as AI)")
    print(f"  True Negatives   : {tn}  (Human correctly identified as Human)")
    print(f"  False Positives  : {fp}  (Human wrongly flagged as AI)")
    print(f"  False Negatives  : {fn}  (AI missed, called Human)")
    print(f"\n  Precision        : {precision:.2%}")
    print(f"  Recall           : {recall:.2%}")
    print(f"  F1 Score         : {f1:.2%}")

    # ── Score distributions ──
    print("\n" + "=" * 60)
    print("SCORE DISTRIBUTIONS")
    print("=" * 60)

    ai_scores    = [r["ai_probability"] for r in results if r["true_label"] == "AI"]
    human_scores = [r["ai_probability"] for r in results if r["true_label"] == "Human"]

    if ai_scores:
        print(f"\n  AI texts    — avg: {sum(ai_scores)/len(ai_scores):.2%}  "
              f"min: {min(ai_scores):.2%}  max: {max(ai_scores):.2%}")
    if human_scores:
        print(f"  Human texts — avg: {sum(human_scores)/len(human_scores):.2%}  "
              f"min: {min(human_scores):.2%}  max: {max(human_scores):.2%}")

    # ── Failure cases ──
    failures = [r for r in results if not r["correct"]]

    print("\n" + "=" * 60)
    print(f"FAILURE CASES ({len(failures)} of {total})")
    print("=" * 60)

    if not failures:
        print("\n  No failures on this test set.")
    else:
        for f in failures:
            print(f"\n  ID       : {f['id']}")
            print(f"  Category : {f['category']}")
            print(f"  True     : {f['true_label']}")
            print(f"  Predicted: {f['predicted_label']}")
            print(f"  Score    : {f['ai_probability']:.2%}")

            # Explain why it failed
            if f["true_label"] == "Human" and f["predicted_label"] == "AI":
                print("  WHY     : False positive — formal human writing resembles AI style")
            elif f["true_label"] == "AI" and f["predicted_label"] == "Human":
                print("  WHY     : False negative — AI text lacks typical markers (short, casual)")

    # ── Category breakdown ──
    print("\n" + "=" * 60)
    print("PERFORMANCE BY CATEGORY")
    print("=" * 60)

    categories = {}
    for r in results:
        cat = r["category"]
        if cat not in categories:
            categories[cat] = {"correct": 0, "total": 0}
        categories[cat]["total"] += 1
        if r["correct"]:
            categories[cat]["correct"] += 1

    for cat, stats in categories.items():
        acc = stats["correct"] / stats["total"]
        bar = "█" * stats["correct"] + "░" * (stats["total"] - stats["correct"])
        print(f"  {cat:<30} {bar}  {acc:.0%}")

    # ── Known limitations ──
    print("\n" + "=" * 60)
    print("KNOWN LIMITATIONS")
    print("=" * 60)
    print("""
  1. DOMAIN BIAS
     Model trained on Wikipedia-style text only.
     Formal human writing scores high (false positives).
     Casual AI writing scores low (false negatives).

  2. SINGLE AI SOURCE
     Only trained on GPT-5 Nano rewrites.
     Claude, Gemini, LLaMA may score lower than expected.

  3. CONTEXT WINDOW
     512-token limit. Long texts are chunked and averaged.
     Score for a 5000-word essay may be less reliable.

  4. ADVERSARIAL WEAKNESS
     Lightly paraphrased AI text evades detection.
     Adding typos, contractions, or casual phrasing reduces score.

  5. CALIBRATION
     Temperature scaling (T=2.5) applied to soften overconfidence.
     Scores in 45-65% range are genuinely uncertain.
     Do not use for consequential decisions.
    """)

    # ── Save report to file ──
    report = {
        "date": datetime.now().isoformat(),
        "model": settings.MODEL_ID,
        "temperature": settings.TEMPERATURE,
        "threshold": threshold,
        "metrics": {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "total": total,
            "correct": correct,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        },
        "results": results,
    }

    report_path = os.path.join(os.path.dirname(__file__), "eval_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nFull report saved to: {report_path}")
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    run_evaluation()