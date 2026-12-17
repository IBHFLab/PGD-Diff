"""Original AB45 training with exact feature caching and per-epoch timing.

No changes to the native model, loss, optimizer, batches, or epoch budget.
Both arms must use this same adapter. Do not run both arms concurrently.
"""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
import json
import sys
import time
from pathlib import Path


def main():
    if '--help' in sys.argv or '-h' in sys.argv:
        import run_structure_AB45_base as original
        original.main()
        return
    if '--stage' not in sys.argv or sys.argv[sys.argv.index('--stage') + 1] != 'train':
        raise SystemExit('This adapter is for --stage train only; use original script for other stages.')
    import pytorch_lightning as pl
    import esmc_feature_client as client_module
    import run_structure_AB45_base as original
    from esmc_training_cache import ExactTrainingCache

    holder = {}

    def shared():
        if 'client' not in holder:
            # Shared between the two arms, with no labels, coordinates, or model state.
            holder['client'] = ExactTrainingCache(_PGD_ROOT /
                                                 'structure_AB45' / 'frozen_ESMC_exact_cache.sqlite')
        return holder['client']

    class Timing(pl.Callback):
        def on_train_epoch_start(self, trainer, model):
            self.started = time.perf_counter()
            self.before = shared().statistics()

        def on_train_epoch_end(self, trainer, model):
            client = shared()
            client.flush()
            after = client.statistics()
            seconds = time.perf_counter() - self.started
            record = dict(epoch=int(trainer.current_epoch), epoch_seconds=seconds,
                          statistics=after,
                          epoch_new_embeddings=after['new_embeddings'] - self.before['new_embeddings'],
                          epoch_feature_lookup_seconds=after['feature_lookup_seconds'] - self.before['feature_lookup_seconds'])
            output = Path(trainer.logger.log_dir) / 'performance_cache.jsonl'
            with output.open('a', encoding='utf-8') as f:
                f.write(json.dumps(record) + '\n')
            print(f"\nCACHE  epoch={trainer.current_epoch + 1} seconds={seconds:.1f} "
                  f"new_ESMC={record['epoch_new_embeddings']} cumulative_hit_fraction={after['hit_fraction']:.3f}", flush=True)

    trainer_class = pl.Trainer

    class CachedTrainer(trainer_class):
        def __init__(self, *args, **kwargs):
            kwargs['callbacks'] = [*kwargs.get('callbacks', []), Timing()]
            super().__init__(*args, **kwargs)

    client_module.shared_client = shared
    pl.Trainer = CachedTrainer
    try:
        original.main()
    finally:
        pl.Trainer = trainer_class
        if 'client' in holder:
            holder['client'].close()


if __name__ == '__main__':
    main()
