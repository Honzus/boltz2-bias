"""Optional helper: run the Boltz command-line tool on an Apple-silicon CPU in full precision.

Boltz is the protein structure predictor used in this project. Its default mixed precision is
not supported on Apple-silicon CPUs, so this wrapper forces 32-bit floats and then calls the
normal Boltz CLI with the same arguments. It is not needed for the analysis, which only reads
the saved predictions. Usage: python inference/cpu_predict.py predict <input.yaml> [boltz options]
"""
import boltz.main as boltz_main


def use_full_precision():
    trainer = boltz_main.Trainer

    def full_precision_trainer(*args, **kwargs):
        kwargs["precision"] = "32-true"
        return trainer(*args, **kwargs)

    boltz_main.Trainer = full_precision_trainer


if __name__ == "__main__":
    use_full_precision()
    boltz_main.cli()
