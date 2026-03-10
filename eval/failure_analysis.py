from eval.visualize import show_example

def analyze_failures(model, records):
    records.sort(key=lambda x: x[0])
    worst = records[:5]
    best = records[-5:]

    print("===== Worst 5 Predictions =====")
    for iou, sample in worst:
        show_example(model, sample, iou)

    print("===== Best 5 Predictions =====")
    for iou, sample in reversed(best):
        show_example(model, sample, iou)
