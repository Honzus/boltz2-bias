"""Run the standard Boltz CLI in full precision on a CPU (for Apple ARM CPUs)."""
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
