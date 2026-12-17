from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

root = Path(__file__).resolve().parent.parent
tissues = ['blood', 'brain', 'breast', 'cervix', 'liver', 'lung', 'prostate', 'skin']
results = []
for model in ['MLP_only', 'Prefix_MLP']:
    data = pd.read_csv(root / 'epoch30_20each' / model / 'epoch30_20each_predictions.csv')
    for reference in ['Test', 'Training']:
        predictions = data[reference + '_nearest_tissue']
        results.append(dict(model=model, reference=reference,
                            agreement=accuracy_score(data.tissue, predictions),
                            macro_f1=f1_score(data.tissue, predictions, labels=tissues,
                                              average='macro', zero_division=0)))
pd.DataFrame(results).to_csv(root / 'metrics' / 'recomputed_metrics.csv', index=False)
print(pd.DataFrame(results).to_string(index=False))
